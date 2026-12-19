# Single Scattering Approximation

Also called: Direct Lighting in Participating Media, First Born approximation (ray analog), Low-Albedo Approximation, Ray-Tracing with Single Scattering (Low-Albedo Approximation), Single Scattering Approximation for Speckle Correlation, Single Scattering Integral, Single scattering correlation

## Overview
The Single Scattering Approximation simplifies the volume rendering integral by assuming that light undergoes at most one scattering event before reaching the viewer, effectively treating in-scattered radiance as direct lighting from sources [S1, unofficial][S4, book]. It differs from multiple scattering models by ignoring the recursive illumination of the medium, making it suitable for optically thin or low-albedo volumes where glow and deep shadowing are negligible [S4, book]. This method serves as the foundation for efficient real-time rendering and analytical solutions in participating media [S4, book][S3, unofficial].

## How it works
### Inputs and Outputs
- **Inputs**: Volume density field $\sigma_t(\mathbf{x})$ (extinction coefficient), scattering coefficient $\sigma_s(\mathbf{x})$, absorption coefficient $\sigma_a(\mathbf{x})$, phase function $p(\mathbf{x}, \vec{\omega}', \vec{\omega})$, light source definitions (position, intensity, direction), and camera ray parameters [S4, book][S3, unofficial].
- **Outputs**: Radiance $L$ along each camera ray [S4, book].

### Data Structures
- **Volume Grid**: A 3D texture or grid storing $\sigma_t, \sigma_s, \sigma_a$ per voxel [S4, book][S3, unofficial].
- **Shadow Map/Table**: Precomputed transmission values $T(\mathbf{x}, \mathbf{x}_L)$ from light sources to volume points, or a 1D/2D texture representing shadowing along light directions [S4, book][S3, unofficial].

### Steps
1. **Precompute Incident Radiance (Shadowing)**:
   For each point $\mathbf{x}$ in the volume, compute the incident radiance $I_0(\mathbf{x}, \vec{\omega}_L)$ from light sources. This involves attenuating the source intensity $L_0$ by the optical depth along the path from the light to $\mathbf{x}$ [S4, book]:
   $$ I(\mathbf{x}, \vec{\omega}') = L_0 \exp\left(-\int_0^D \sigma_t(\mathbf{x} - s\vec{\omega}') ds\right) $$
   where $D$ is the distance to the volume entry point from the light, and $\vec{\omega}'$ is the light direction [S4, book].
   - *Optimization*: For point lights, shoot secondary rays from sampling points to lights [S3, unofficial]. Use a shadow table to reuse previous transmission calculations: $I(\mathbf{x}_s) e^{-\tau(\mathbf{x}_s, \mathbf{x}_2)} = I(\mathbf{x}_s) e^{-\tau(\mathbf{x}_s, \mathbf{x}_1)} e^{-\tau(\mathbf{x}_1, \mathbf{x}_2)}$ [S3, unofficial].
   - *Hardware Optimization*: For gridded data, move a sampling plane perpendicular to the light direction in discrete steps, using texture mapping hardware to compute shadows efficiently [S4, book].

2. **Integrate Single Scattering along Camera Ray**:
   For each camera ray, integrate the in-scattered radiance. The in-scattered radiance $L_s$ at point $\mathbf{x}_t$ in direction $\vec{w}$ (towards camera) is approximated by integrating the incident radiance from lights over the sphere, weighted by the phase function [S1, unofficial]:
   $$ L_s(\mathbf{x}_t, \vec{w}) = \int_{S^2} p(\mathbf{x}_t, \vec{w}', \vec{w}) L_i(\mathbf{x}_t, \vec{w}') d\vec{w}' $$
   where $L_i$ is the incident radiance from lights (computed in Step 1) or 0 [S1, unofficial].
   - *Discrete Implementation*: If only point lights are present, the spherical integral becomes a sum over light sources [S3, unofficial]. For each light $j$ at position $\mathbf{x}_j$:
     $$ L_s(\mathbf{x}_t, \vec{w}) \approx \sum_j p(\mathbf{x}_t, \vec{\omega}_j, \vec{w}) I_0(\mathbf{x}_t, \vec{\omega}_j) $$
   - *Volume Rendering Integration*: Combine with transmission from the camera to $\mathbf{x}_t$:
     $$ L = \int_{t_{near}}^{t_{far}} \sigma_s(\mathbf{x}(t)) p(\mathbf{x}(t), \vec{\omega}_L, \vec{w}) I_0(\mathbf{x}(t), \vec{\omega}_L) e^{-\int_{t_{near}}^t \sigma_t(\mathbf{x}(u)) du} dt $$

3. **Neumann Series Truncation (Theoretical Basis)**:
   The full transport equation is $I = I_0 + \hat{M}I$, where $\hat{M}$ is the scattering operator [S3, unofficial]. The solution is the Neumann series $I = \sum_{i=0}^{\infty} \hat{M}^i I_0$. Single scattering corresponds to keeping only the $i=1$ term (or $i=0$ for direct, $i=1$ for single scatter) [S3, unofficial].

### Parameters
- **Albedo**: $\sigma_s / \sigma_t$. The approximation is valid for low albedo [S4, book][S3, unofficial].
- **Optical Depth (OD)**: $\sigma_t L$. Useful for low to medium ODs; fails for OD > 1 where multiple scattering dominates [S2].
- **Validity Criterion**: The spectral radius of the integral operator $\hat{M}$ must be smaller than 1 [S3, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def single_scattering_approximation(origin, direction, t_near, t_far, num_samples, volume_grid, lights):
    """
    Renders a single camera ray using the Single Scattering Approximation.
    """
    total_radiance = [0.0, 0.0, 0.0]
    transmittance = 1.0
    step_size = (t_far - t_near) / num_samples
    
    for i in range(num_samples):
        t = t_near + i * step_size
        x = origin + direction * t
        
        sigma_t = volume_grid.get_extinction(x)
        sigma_s = volume_grid.get_scattering(x)
        
        # Compute in-scattered radiance from all lights
        in_scattered = [0.0, 0.0, 0.0]
        for light in lights:
            # Incident radiance from light to x: I_0 = L_0 * exp(-tau)
            # tau is the optical depth from light to x
            tau_light = volume_grid.get_optical_depth_to_light(x, light)
            incident_radiance = light.intensity * math.exp(-tau_light)
            
            phase = volume_grid.get_phase_function(x, light.direction, direction)
            
            # Contribution: sigma_s * phase * incident_radiance
            in_scattered += sigma_s * phase * incident_radiance
            
        # Accumulate: T(t) * sigma_s * p * I_0 * dt
        contribution = transmittance * in_scattered * step_size
        total_radiance += contribution
        
        # Update transmittance for next step: T(t+dt) = T(t) * exp(-sigma_t * dt)
        transmittance *= math.exp(-sigma_t * step_size)
        
        if transmittance < 1e-6:
            break
            
    return total_radiance
```

### Edge Cases and Pitfalls
- **High Optical Depth**: The approximation fails when OD > 1, as multiple scattering becomes significant [S2].
- **Ballistic Term**: At zero illuminator displacement ($\Delta=0$), the correlation equals total multi-path intensity, causing a gap with the approximation [S2].
- **Central Angles**: Correlation measurements at central angles are corrupted by the ballistic (unscattered) term [S2].
- **Glow**: The approximation ignores glow (light emitted by the volume itself due to scattering), which can be significant in dense media [S4, book].

## Subtopics

### [Eye Scattering Recurrence](5316-eye-scattering-recurrence.md)
The Eye Scattering Recurrence computes the light exiting each particle in a volume toward the viewer, assuming single scattering events relative to the viewing direction. It solves the problem of determining visible brightness by combining the transmitted light from previous particles with the light scattered by the current particle toward the camera. It differs from its sibling, Multiple Forward Scattering, which computes light incident on particles from the light source; this method uses the precomputed incident light to determine scattering toward the viewer.

### [Single-Event In-Scattering Approximation](19953-single-event-in-scattering-approximation.md)
The Single-Event In-Scattering Approximation estimates the total in-scattered radiance due to direct illumination along a ray path in participating media. It solves the computational bottleneck of integrating contributions from all $N$ scattering events by selecting a single representative sample $(X, W)$ per path to approximate the expectation value $\bar{L}$. Unlike its sibling [Eye Scattering Recurrence](5316-eye-scattering-recurrence.md), which may iterate or recurse, this method reduces the multi-event sum to a single Monte Carlo sample, maintaining unbiasedness in the expectation over many paths while significantly accelerating rendering.

### Monochromatic Mie Scattering Shading
Treating Mie scattering intensity $I_{SM}$ as monochromatic to occupy only one channel in the scattering texture, then shading it during rendering [S5]. Multiply the monochromatic Mie scattering intensity by the attenuated direct illumination $I_0^I$ during rendering [S5]. Alternatively, one could use the proportionality rule from [Bruneton and Neyret 2008] instead of multiplying by attenuated direct illumination [S5].

### Simple Compositing Illumination Approximation
An approximation of the transport model that ignores scattering, reducing the illumination equation to a form equivalent to standard volume compositing [S6, book]. The simplified intensity is $I(t_0, \vec{\omega}) = \int_{t_0}^{\infty} E(\tau) e^{(-\int_{t_0}^{t} \sigma_a(\tau) \, d\tau)} \, d\tau$ [S6, book]. This can be expressed as a discrete summation $I(t_{near}, \vec{\omega}) = \sum_{t = t_{near}}^{t \leq t_{far}} \alpha(t) \prod_{t' = t_{near}}^{t' < t_{far}}(1 - a(t'))$ or recursively $I(t_n, \vec{\omega}) = \alpha(t_n) + (1 - \alpha(t_n)) I(t_{n+1}, \vec{\omega})$ [S6, book]. This simplification produces images that do not appear realistic because it reduces the illumination model to simple compositing [S6, book].

## Operating characteristics
- **Time Complexity**: $O(N \cdot L)$, where $N$ is the number of samples along the ray and $L$ is the number of light sources. Precomputing shadows can reduce this to $O(N)$ if shadow lookups are $O(1)$ [S3, unofficial][S4, book].
- **Memory Complexity**: Not given in the sources.
- **Performance**: With equi-angular sampling, each image can be rendered in less than 10 minutes with <100 spp using path tracing [S1, unofficial]. Real-time performance is achievable with precomputed scattering textures [S5].
- **Strengths**: Efficient, simple to implement, and suitable for optically thin volumes where glow and deep shadowing are negligible [S4, book][S3, unofficial].
- **Limitations**: Fails for dense media (high OD), ignores glow and multiple scattering, inaccurate for high albedo [S4, book][S2].
- **When to Use**: Real-time rendering of fog, smoke, or thin clouds; educational purposes; as a base for more complex approximations [S4, book][S5].
- **When Not to Use**: Dense media, scenes with significant glow, or when high accuracy for multiple scattering is required [S4, book][S2].

## Background
The Single Scattering Approximation originates from the Neumann series expansion of the radiative transfer equation, where higher-order terms (multiple scattering) are truncated [S3, unofficial]. It is widely used in volume rendering for its simplicity and efficiency [S4, book]. The approximation is also known as the "low-albedo approximation" when emphasizing the condition on scattering probability [S3, unofficial]. In the context of speckle correlation, it is referred to as the "First Born approximation" (ray analog) [S2]. The method has been implemented in various forms, including precomputed shadow maps [S4, book], shadow tables [S3, unofficial], and real-time scattering textures [S5].

## Sources
[S1] l0exy1h/VolumetricPathTracing-public, https://github.com/l0exy1h/VolumetricPathTracing-public, fetched 2026-10-26 (unofficial)
[S2] Direct acquisition of volumetric scattering phase function using speckle correlations, https://zenodo.org/records/7660182, fetched 2026-10-26
[S3] Volume Rendering Mathematical Models and Algorithmic Aspects, https://core.ac.uk/works/16970577, fetched 2026-10-29 (unofficial)
[S4] Local and Global Illumination in the Volume Rendering Integral, https://avishek.net/assets/papers/nerfs/local-and-global-illumination-rendering-integral.pdf, fetched 2026-10-27 (book)
[S5] Real-time spectral scattering in large-scale natural participating media, https://doi.org/10.1145/1925059.1925074, fetched 2026-10-28
[S6] Chapter 7 - Advanced Computer Graphics - VTK, https://examples.vtk.org/site/VTKBook/07Chapter7/, fetched 2026-10-29 (book)

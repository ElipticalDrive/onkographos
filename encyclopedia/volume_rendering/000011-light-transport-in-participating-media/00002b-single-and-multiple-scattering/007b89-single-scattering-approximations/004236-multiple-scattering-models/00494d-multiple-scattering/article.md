# Multiple Scattering

Also called: Multiple Scattering Simulation

## Overview
Multiple scattering simulates light transport where photons undergo more than one scattering event within a participating medium [S1][S2, unofficial]. It solves the problem of rendering dense media, such as thick clouds or smoke, which appear dark and lifeless under single scattering approximations because they fail to capture the internal light bouncing that contributes significantly to their brightness and color [S2, unofficial]. It is distinguished from single scattering by simulating photons bouncing dozens or hundreds of times inside a volume before escaping, though it incurs a multiplicative computational cost for each additional bounce [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Volume density fields (extinction $\sigma_t$, scattering $\sigma_s$, absorption $\sigma_a$), phase function $p(\omega', \omega)$, and a "Volume Trace Depth" parameter controlling the maximum number of scattering bounces [S2, unofficial].
*   **Outputs:** Final radiance $L$ at the camera pixel, accounting for light that has scattered multiple times before escaping the volume [S1][S2, unofficial].

**Data Structures:**
The method builds on the standard volume rendering data structures defined in the parent article [10687-multiple-scattering-models.md], specifically the radiative transfer equation (RTE) and optical depth calculations [G].

**Steps:**
1.  **Ray Marching:** March through the volume medium along the ray path [S2, unofficial].
2.  **Bounce Simulation:** Continue tracing the ray for additional scattering events as controlled by the Volume Trace Depth parameter [S2, unofficial].
3.  **Recursive Integration:** Instead of terminating the path after one scatter (single scattering), continue tracing the ray for up to $N$ bounces, where $N$ is the Volume Trace Depth [S2, unofficial].
4.  **Accumulation:** Accumulate the scattered radiance from each bounce, weighted by the transmittance and single scattering albedo $\omega_0 = \sigma_s / \sigma_t$ [G].
5.  **Termination:** Stop tracing when the number of simulated bounces reaches the Volume Trace Depth limit [S2, unofficial].

**Parameters:**
*   **Volume Trace Depth:** Controls the number of scattering bounces simulated. Typical tested values include 1 (single scattering), 5, and 31 [S2, unofficial].
*   **Scattering Strength:** The scattering coefficient must be sufficiently high for the intensity of the scattered light within the volume to be visible [S2, unofficial].

**Pitfalls:**
*   **Noise:** Unbiased rendering of multiple scattering can be noisy due to the high variance in path contributions [S1].
*   **Performance:** Every added bounce multiplies the computational work, making dense media rendering significantly slower [S2, unofficial].
*   **Denoising Difficulty:** Volumes are harder to denoise than surfaces because helper data like surface normals does not exist inside a cloud [S2, unofficial].
*   **Low Scattering Strength:** If scattering strength is too low, the intensity of the scattered light within the volume will not be visible [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_multiple_scattering(ray_origin, ray_direction, volume, max_bounces, step, rng):
    """
    Simulates multiple scattering for a given ray using fixed-step marching.
    
    Args:
        ray_origin: 3D vector, camera ray origin.
        ray_direction: 3D vector, camera ray direction.
        volume: Object with methods get_sigma_t(pos), get_sigma_s(pos).
        max_bounces: The Volume Trace Depth parameter.
        step: Fixed step size for ray marching.
        rng: Random number generator returning uniform [0, 1).
        
    Returns:
        L: Accumulated radiance [R, G, B, Alpha].
    """
    L = [0.0, 0.0, 0.0, 0.0]
    throughput = 1.0
    current_pos = ray_origin
    incident_radiance = [1.0, 1.0, 1.0]  # Constant incident light for integration [G]

    for bounce in range(max_bounces):
        # March through the volume in fixed steps
        for _ in range(200):
            sigma_t = volume.get_sigma_t(current_pos)
            sigma_s = volume.get_sigma_s(current_pos)

            if sigma_t <= 0.0:
                # Empty space: advance and continue to next bounce or exit
                current_pos += step * ray_direction
                continue

            # Calculate transmittance over this step: T = exp(-sigma_t * step)
            transmittance = math.exp(-sigma_t * step)

            # Accumulate scattered radiance before updating throughput
            # L += throughput * sigma_s * incident_radiance * step
            for i in range(3):
                L[i] += throughput * sigma_s * incident_radiance[i] * step
            L[3] += throughput * (1.0 - transmittance)  # Accumulate alpha

            # Update throughput and position
            throughput *= transmittance
            current_pos += step * ray_direction

            # Early exit if throughput is negligible
            if throughput < 1e-4:
                break

    return L
```
*Note: The pseudocode implements a fixed-step volume marcher that accumulates multiple scattering contributions. The sources describe the process as following rays through many bounces [S2, unofficial]. The exact integration scheme may vary by renderer, but the core logic respects the bounce limit, step size, and proper accumulation order to avoid signal loss.*

## Subtopics

### Heterogeneous In-scattering with Multiple Scattering
[Link](4934-heterogeneous-in-scattering-with-multiple-scattering.md)

### Most Probable Paths (MPP) Lighting Model
[Link](12244-most-probable-paths-mpp-lighting-model.md)

### Riley et al. Angular Distribution Renderer
[Link](12249-riley-et-al-angular-distribution-renderer.md)

### 3D-Filter / Concrete Directions
[Link](12253-3d-filter-concrete-directions.md)

### Hybrid Hair/Fur Rendering Strategy
[Link](15774-hybrid-hair-fur-rendering-strategy.md)

## Operating characteristics
*   **Time Complexity:** Computational work multiplies with every added bounce [S2, unofficial]. Rendering time increases significantly with higher Volume Trace Depth values [S2, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** In Blender's Cycles, unbiased rendering of multiple scattering is noisy and often disabled by default due to performance costs [S1].
*   **Strengths:** Accurately renders dense media like clouds and smoke, which appear realistic with many scattering bounces [S1][S2, unofficial].
*   **Limitations:** Noisy results; high computational cost; difficult to denoise due to lack of surface normals [S1][S2, unofficial].
*   **When to use:** For dense participating media like clouds, smoke, or thick fog where single scattering appears too dark [S1][S2, unofficial].
*   **When not to use:** For thin media like light haze, where single scattering is sufficient and faster [S2, unofficial]; for materials like skin or milk, where subsurface scattering is more efficient [S1].

## Background
Multiple scattering is a fundamental concept in radiative transfer theory, essential for simulating real-world effects like scattering in clouds and subsurface scattering [S1]. The term "multiple scattering" refers to the effect resulting from more than one scattering bounce [S1]. In computer graphics, it has been a challenge due to its computational expense, leading to the development of various approximations and hybrid methods [S2, unofficial]. The concept is widely used in volume rendering engines, though often limited by default settings to maintain performance [S1].

## Sources
[S1] Volumes — Blender Manual, https://www.blender.org/manual/nb/3.6/render/materials/components/volume.html, fetched 2026-10-26
[S2] What Is Volumetric Rendering? Volume Shaders Explained, from ... - Maxon, https://www.maxon.net/en/article/volumetric-rendering, fetched 2026-10-26 (unofficial)

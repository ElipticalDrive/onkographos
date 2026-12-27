# Volume Single Scattering (Monte Carlo with Sphere Light)
## Overview
This method computes single scattering radiance in participating media using Monte Carlo integration with a sphere light for background and emission [S1, unofficial]. It differs from its parent [Volume Single Scattering (Monte Carlo with Point Light)](2293-volume-single-scattering-monte-carlo-with-point-light.md) by replacing the point light source with a sphere light and employing equi-angular sampling for distance estimation [S1, unofficial].
## How it works
**Inputs and Outputs:**
- **Inputs:** Ray origin, ray direction, maximum ray distance ($t_{MAX}$), scene objects, volume properties, and sphere light parameters [S1, unofficial].
- **Outputs:** Radiance value for the pixel [S1, unofficial].

**Data Structures:**
- `Vector3`: 3D vector with components $x, y, z$ [S1, unofficial].
- `Color`: Color representation used in the scene [S1, unofficial].
- `Ray`: Defined by origin and direction [S1, unofficial].
- `Object`: Base class for scene geometry [S1, unofficial].
- `Triangle`: Inherits from `Object`, stores vertices $A, B, C$, normal, distance, and color [S1, unofficial].

**Steps:**
1. **Calculate Background Radiance:** Compute the background radiance using the sphere light [S1, unofficial].
   - Call `getPixelColorWithSphereLight(objects, id, t_MAX, ray, hitPoint, 1, Importance_Solid_Angle)` [S1, unofficial].
2. **Set Sampling Mode:** Set the 1D sampling mode to `EquiAngular` [S1, unofficial].
   - `sampleMode1D sampleMode = EquiAngular` [S1, unofficial].
3. **Monte Carlo Integration Loop:** For each sample:
   a. **Sample Distance:** Sample the distance $t_{sample}$ along the ray using the `EquiAngular` mode [S1, unofficial].
   b. **Calculate Sample Point:** Compute the sample position $x_{sample} = \text{ray.origin} + t_{sample} \cdot \text{ray.direction}$ [G].
   c. **Calculate Light Radiance ($L_e$):** Compute the radiance arriving at $x_{sample}$ from the sphere light [S1, unofficial].
      - Call `getPixelColorWithSphereLight(objects, -1, t_sample, ray, hitPoint, 1, Importance_Solid_Angle)` [S1, unofficial].
   d. **Calculate Transmittance from Light:** Compute the transmittance from the sample point to the light source [S1, unofficial].
      - `transmittanceFromLight = volume->getTransmittanceHomogeneos(x_sample, light.getLightPosition())` [S1, unofficial].
   e. **Accumulate Radiance:** Add the contribution to the total radiance [G].
4. **Average and Return:** Average the accumulated radiance over the number of samples and return the result [G].

**Formulas:**
- Background Radiance: $L_{bg} = \text{getPixelColorWithSphereLight}(\dots)$ [S1, unofficial].
- Sampled Distance: $t_{sample}$ is drawn using the `EquiAngular` mode [S1, unofficial].
- Sample Point: $x_{sample} = o + t_{sample} \cdot d$ [G].
- Light Radiance: $L_e = \text{getPixelColorWithSphereLight}(\dots)$ [S1, unofficial].
- Transmittance from Light: $T(x_{sample}, L) = \text{getTransmittanceHomogeneos}(x_{sample}, L_{pos})$ [S1, unofficial].
- Total Radiance: $L = \frac{1}{N} \sum_{i=1}^{N} \text{contribution}_i$ [G].

**Parameters:**
- `sampleMode1D`: Set to `EquiAngular` [S1, unofficial].
- `Importance_Solid_Angle`: Sampling mode for sphere light [S1, unofficial].

**Edge Cases and Pitfalls:**
- Precision issues may occur with small distances or large scene scales [G].
- Boundary conditions for ray-volume intersections require careful handling [G].
- The exact equi-angular mapping formula and transmittance implementation are not provided in the sources [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random

class Vector3:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z
    def __mul__(self, scalar):
        return Vector3(self.x * scalar, self.y * scalar, self.z * scalar)
    def __rmul__(self, scalar):
        return self.__mul__(scalar)
    def __add__(self, other):
        return Vector3(self.x + other.x, self.y + other.y, self.z + other.z)

def get_radiance(ray_origin, ray_direction, t_max, objects, volume, sphere_light, num_samples):
    # Step 1: Calculate background radiance using sphere light [S1, unofficial]
    background = get_pixel_color_with_sphere_light(objects, 0, t_max, ray_origin, ray_direction, 1, "Importance_Solid_Angle")

    # Step 2: Set sampling mode to EquiAngular [S1, unofficial]
    sample_mode = "EquiAngular"

    total_radiance = Vector3(0.0, 0.0, 0.0)

    # Step 3: Monte Carlo loop
    for i in range(num_samples):
        # Step 3a: Sample distance using EquiAngular mode [S1, unofficial]
        # Exact equi-angular sampling formula not provided in sources [S1, unofficial]
        u = random.uniform(0.0, 1.0)
        t_sample = t_max * u

        # Step 3b: Calculate sample point [G]
        x_sample = ray_origin + t_sample * ray_direction

        # Step 3c: Calculate Le using sphere light [S1, unofficial]
        Le = get_pixel_color_with_sphere_light(objects, -1, t_sample, ray_origin, ray_direction, 1, "Importance_Solid_Angle")

        # Step 3d: Calculate transmittance from light [S1, unofficial]
        transmittance_from_light = volume.get_transmittance_homogeneous(x_sample, sphere_light.get_light_position())

        # Step 3e: Accumulate radiance [G]
        # Exact accumulation formula not provided in sources [S1, unofficial]
        total_radiance = total_radiance + Le * transmittance_from_light

    # Step 4: Average and return [G]
    average_radiance = total_radiance / num_samples
    return average_radiance

def get_pixel_color_with_sphere_light(objects, id, t_max, origin, direction, flag, mode):
    # Implementation not provided in sources [S1, unofficial]
    return Vector3(0.0, 0.0, 0.0)
```
## Subtopics

### [Main Ray Marching with Frostbite Integration](4931-main-ray-marching-with-frostbite-integration.md)
Main Ray Marching with Frostbite Integration is a GPU-based technique for calculating single scattering in isotropic participating media and airlight contributions. It solves the volume rendering equation by ray marching along view directions, accumulating radiance using a specific integration scheme from the Frostbite engine that handles transmittance, inscatter, and early termination. It is distinguished from its parent [Volume Single Scattering (Monte Carlo with Sphere Light)](4549-volume-single-scattering-monte-carlo-with-sphere-light.md) by using deterministic ray marching rather than Monte Carlo sampling with sphere lights, making it suitable for real-time applications where deterministic results and early termination optimizations are prioritized over variance reduction for complex lighting.

### Spherical Lighting
Spherical Lighting is a technique that mimics blackbody radiation in a unit area, approximating area diffuse lights with a sampling of point lights [S2, unofficial]. It addresses computational challenges in fire and smoke rendering by using selective light sampling based on distance and importance sampling of multiple scattering directions [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Performance:** Not given in the sources.
- **Strengths:** Not given in the sources.
- **Limitations:** Not given in the sources.
- **When to Use:** Not given in the sources.
- **When Not to Use:** Not given in the sources.
## Background
This method is part of the VolumeSingleScattering project by WangYue, implemented in C++ [S1, unofficial]. It extends the basic Monte Carlo single scattering approach to support sphere lights, providing more realistic lighting in participating media [S1, unofficial].
## Sources
[S1] wangyuehi/VolumeSingleScattering, https://github.com/wangyuehi/VolumeSingleScattering, fetched 2026-10-26 (unofficial)
[S2] Visualization of Smoke and Fire Data Based on the Fire Dynamics Simulation Model, https://doi.org/10.13016/m2bm1b, fetched 2026-10-26 (unofficial)

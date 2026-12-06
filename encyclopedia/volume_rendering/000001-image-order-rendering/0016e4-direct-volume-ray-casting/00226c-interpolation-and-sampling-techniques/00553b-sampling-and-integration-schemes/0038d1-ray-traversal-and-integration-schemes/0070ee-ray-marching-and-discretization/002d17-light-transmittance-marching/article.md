# Light Transmittance Marching

Also called: Light Marching, Light Transmissance March, Nested Light Ray Sampling, Nested Raymarching for Light Sampling, Secondary light march, Shadow Raymarching in Volume

## Overview
Light Transmittance Marching computes physically accurate lighting in participating media by casting a secondary raymarch from each sample point on the primary view ray towards the light source to calculate absorbed light (transmittance) [S1, unofficial][S2, unofficial]. It sets itself apart from standard direct volume ray casting by introducing a nested integration loop for lighting, trading computational cost for accurate shadowing and absorption effects within the volume [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Primary ray origin, primary ray direction, entry/exit bounds of the volume, scene density function, light source position/direction, light intensity/color, absorption coefficient, and step counts for primary and light sampling [S1, unofficial][S2, unofficial].
*   **Outputs:** The final color (radiance) for the pixel, including the contribution of light attenuated by the volume [S1, unofficial][S2, unofficial].

**Data Structures:**
*   **Scene Function:** A function or texture lookup that returns density $\rho$ at a given 3D position [S1, unofficial][S2, unofficial].
*   **Constants:**
    *   `MAX_STEPS`: Number of steps for the primary view ray march [S1, unofficial].
    *   `MAX_STEPS_LIGHTS` (or `NUM_LIGHT_STEPS`): Number of steps for the secondary light march [S1, unofficial][S2, unofficial].
    *   `MARCH_SIZE` (or `stepSize`): Step size for the primary ray [S1, unofficial][S2, unofficial].
    *   `LIGHT_MARCH_SIZE`: Step size for the light ray [S1, unofficial].
    *   `ABSORPTION_COEFFICIENT`: The coefficient used in Beer's Law [S1, unofficial].
    *   `LIGHT_DIRECTION`: Normalized vector from the sample point to the light source [S1, unofficial][S2, unofficial].

**Numbered Steps:**
1.  Initialize the primary ray march loop from the camera origin along the view direction [S1, unofficial][S2, unofficial].
2.  For each step $i$ in the primary loop:
    a. Calculate the current position $p$ on the view ray [S1, unofficial][S2, unofficial].
    b. Sample the density $\rho(p)$ at $p$ [S1, unofficial][S2, unofficial].
    c. If $\rho(p) > 0$:
        i.   Initiate a nested "light march" loop starting from $p$ towards the light source [S1, unofficial][S2, unofficial].
        ii.  Initialize `totalDensity` to 0.0 [S1, unofficial][S2, unofficial].
        iii. For each step $j$ in the light march loop:
             1. Advance position along the light direction: $p_{light} = p + \vec{L} \cdot (j+1) \cdot \Delta s_{light}$ [S1, unofficial][S2, unofficial].
             2. Sample density $\rho(p_{light})$ [S1, unofficial][S2, unofficial].
             3. Accumulate density: `totalDensity` += $\rho(p_{light}) \cdot \Delta s_{light}$ [S2, unofficial] or `totalDensity` += $\rho(p_{light})$ [S1, unofficial].
        iv.  Calculate light transmittance $T_{light}$ using Beer's Law:
             $$T_{light} = e^{-\sigma_a \cdot \text{totalDensity}}$$ [S1, unofficial][S2, unofficial]
             where $\sigma_a$ is the absorption coefficient [S1, unofficial][S2, unofficial].
        v.   Update the primary ray's accumulated transmittance: $T_{view} = T_{view} \cdot T_{light}$ [S1, unofficial].
        vi.  Add to the accumulated light energy: $E = E + T_{view} \cdot \rho(p)$ [S1, unofficial].
    d. Advance primary ray position [S1, unofficial][S2, unofficial].
3.  Return the accumulated light energy [S1, unofficial][S2, unofficial].

**Formulas:**
*   **Beer's Law (Transmittance):**
    $$T = e^{-\sigma_a \tau}$$
    Where:
    *   $T$ is the transmittance [S1, unofficial][S2, unofficial].
    *   $\sigma_a$ is the absorption coefficient (e.g., 0.9) [S1, unofficial].
    *   $\tau$ is the optical depth, calculated as the sum of density samples multiplied by step size (or just sum of densities depending on implementation normalization) [S1, unofficial][S2, unofficial].
*   **Light Input at Point:**
    $$L_{in} = L_{source} \cdot e^{-\tau_{light}}$$ [S2, unofficial]

**Parameters (Typical Values from Sources):**
*   `MAX_STEPS_LIGHTS`: 6 [S1, unofficial].
*   `ABSORPTION_COEFFICIENT`: 0.9 [S1, unofficial].
*   `marchSize` (Light): 0.03 [S1, unofficial].
*   `MARCH_SIZE` (Primary): 0.16 [S1, unofficial].
*   `MAX_STEPS` (Primary): 50 [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Performance:** The nested loop significantly increases algorithmic complexity. To maintain frame rate, one must reduce primary ray steps or reduce the complexity of the density function (e.g., fewer FBM octaves) [S1, unofficial].
*   **Precision:** The step size for the light march must be small enough to capture thin shadows but large enough to avoid excessive computation [G].
*   **Boundary Conditions:** The light march should ideally stop if it exits the volume or reaches the light source to avoid sampling empty space unnecessarily, though the provided sources assume a bounded volume or infinite light direction sampling [S1, unofficial][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def light_transmittance_march(ray_origin, ray_direction, scene_function, light_direction,
                              max_steps_primary, max_steps_light, march_size_primary, 
                              march_size_light, absorption_coefficient):
    """
    Computes volume rendering with light transmittance marching.
    
    Args:
        ray_origin: vec3, origin of the view ray.
        ray_direction: vec3, normalized direction of the view ray.
        scene_function: function(pos) -> float, returns density at position.
        light_direction: vec3, normalized direction towards the light source.
        max_steps_primary: int, number of steps for the view ray.
        max_steps_light: int, number of steps for the light ray.
        march_size_primary: float, step size for the view ray.
        march_size_light: float, step size for the light ray.
        absorption_coefficient: float, sigma_a for Beer's Law.
        
    Returns:
        float, accumulated light energy (color component).
    """
    accumulated_light = 0.0
    accumulated_transmittance = 1.0
    
    for i in range(max_steps_primary):
        depth = march_size_primary * i
        current_pos = ray_origin + ray_direction * depth
        
        density = scene_function(current_pos)
        
        if density > 0.0:
            total_density_light = 0.0
            
            for j in range(max_steps_light):
                # Fixed position update: uses absolute offset to avoid accumulation bug in source [S1, unofficial]
                light_sample_pos = current_pos + light_direction * march_size_light * (j + 1)
                light_density = scene_function(light_sample_pos)
                
                # Accumulate density per source [S2, unofficial]
                total_density_light += light_density * march_size_light
            
            # Calculate transmittance using Beer's Law per source [S1, unofficial][S2, unofficial]
            transmittance = math.exp(-absorption_coefficient * total_density_light)
            
            # Update accumulated transmittance for the view ray per source [S1, unofficial]
            accumulated_transmittance *= transmittance
            
            # Add to light energy per source [S1, unofficial]
            accumulated_light += accumulated_transmittance * density
            
    return accumulated_light
```

## Subtopics

### [Light-space transmittance volumes](20069-light-space-transmittance-volumes.md)
A technique that pre-calculates optical depth from light sources into a 3D grid, allowing receivers to look up transmittance via interpolation. It shifts the computational burden from per-receiver ray marching to a single per-cluster grid construction, serving as the volume rendering equivalent of deep shadow maps.

## Operating characteristics
*   **Time Complexity:** $O(N \cdot M)$, where $N$ is the number of steps in the primary ray march and $M$ is the number of steps in the nested light march [S1, unofficial]. The algorithmic complexity increases due to the nested loop [S1, unofficial].
*   **Memory Complexity:** $O(1)$ auxiliary memory per pixel, assuming the scene function is evaluated on the fly or accessed from a texture [G].
*   **Measured Performance:** With `MAX_STEPS_LIGHTS` set to 6 and `MAX_STEPS` to 50, the method is computationally expensive [S1, unofficial]. Maintaining a decent frame rate requires reducing the complexity of the density function (e.g., fewer FBM octaves) or reducing primary ray steps [S1, unofficial].
*   **Strengths:** Provides physically accurate lighting and shadowing within participating media [S1, unofficial][S2, unofficial].
*   **Limitations:** High computational cost due to nested loops [S1, unofficial].
*   **When to use:** When accurate volumetric lighting and shadows are required and performance budget allows for nested sampling [S1, unofficial].
*   **When not to use:** When performance is critical and approximate lighting is acceptable [G].

## Background
Light Transmittance Marching is used in real-time volumetric rendering, particularly for clouds and fog [S1, unofficial][S2, unofficial]. The method is based on the physical principle of Beer's Law, which describes the attenuation of light as it passes through a medium [S1, unofficial][S2, unofficial]. The nested raymarching approach is a direct application of this principle to compute the light reaching each sample point in the volume [S1, unofficial].

## Sources
[S1] Real-time dreamy Cloudscapes with Volumetric Raymarching, https://blog.maximeheckel.com/posts/real-time-cloudscapes-with-volumetric-raymarching/, fetched 2026-10-28 (unofficial)
[S2] Volumetric Cloud Rendering - Jack Tollenaar, https://www.jacktollenaar.top/articles/clouds.html, fetched 2026-10-29 (unofficial)

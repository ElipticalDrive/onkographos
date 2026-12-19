# Main Ray Marching with Frostbite Integration

Also called: Frostbite Volume Integration

## Overview
Main Ray Marching with Frostbite Integration is a GPU-based technique for calculating single scattering in isotropic participating media and airlight contributions [S1, unofficial]. It solves the volume rendering equation by ray marching along view directions, accumulating radiance using a specific integration scheme from the Frostbite engine that handles transmittance, inscatter, and early termination [S2, unofficial]. It is distinguished from its parent [Volume Single Scattering (Monte Carlo with Sphere Light)](4549-volume-single-scattering-monte-carlo-with-sphere-light.md) by using deterministic ray marching rather than Monte Carlo sampling with sphere lights, making it suitable for real-time applications where deterministic results and early termination optimizations are prioritized over variance reduction for complex lighting [S1, unofficial][S2, unofficial].

## How it works
**Inputs:**
- Ray origin $O$ and direction $D$.
- Bounding volume of the participating medium.
- Medium properties: scattering coefficient $\sigma_s$, extinction coefficient $\sigma_t$, phase function parameters.
- Lighting: Emission (distance glow), ambient light, and directional light (sun).

**Outputs:**
- Accumulated radiance $L$.
- Total transmittance $T_{total}$ (passed by reference).

**Data Structures:**
- No complex data structures required; operates on scalar values and vectors per ray step.

**Steps:**
1. **Intersection:** Determine if the ray intersects the bounding volume. If no intersection, return black radiance ($L=0$) and $T_{total}=1$.
2. **Initialization:** Set $L = 0$. Initialize $T_{total}$ to 1.0.
3. **Phase Function:** Calculate the phase function value $P(\theta)$ for the current step. The method uses a mixture of Henyey-Greenstein phase functions:
   $$ P(\theta) = 0.7 \cdot HG(-0.3, \cos\theta) + 0.3 \cdot HG(0.3, \cos\theta) $$
   where $\theta$ is the angle between the view direction and the light direction.
4. **Loop:** For each step along the ray:
   a. **Density Check:** If local density $\rho > 0$:
      i. Calculate sample coefficients: $\sigma_{s,step} = \sigma_s \cdot \rho$, $\sigma_{t,step} = \sigma_t \cdot \rho$.
      ii. Calculate inscatter $L_{inscatter}$:
          $$ L_{inscatter} = L_{emission} + L_{ambient} + L_{sun} \cdot P(\theta) \cdot \tau_{light} $$
          where $\tau_{light}$ is the transmittance from the light source to the current point (calculated via `lightRay(org, p, cosTheta)`).
      iii. Scale inscatter by scattering coefficient:
          $$ L_{inscatter} = L_{inscatter} \cdot \sigma_{s,step} $$
      iv. Calculate step transmittance:
          $$ T_{step} = \exp(-\sigma_{t,step} \cdot \Delta s) $$
          where $\Delta s$ is the step size.
      v. **Frostbite Integration:** Update radiance $L$:
          $$ L = L + T_{total} \cdot \frac{L_{inscatter} - L_{inscatter} \cdot T_{step}}{\sigma_{t,step}} $$
          Note: If $\sigma_{t,step}$ is zero or near-zero, this term should be handled to avoid division by zero [G].
      vi. Update total transmittance:
          $$ T_{total} = T_{total} \cdot T_{step} $$
      vii. **Early Termination:** If $\|T_{total}\| \le 10^{-3}$, set $T_{total} = 0$ and return $L$.
   b. **Step Forward:** Update position $p = p + D \cdot \Delta s$.

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def frostbite_volume_integration(ray_origin, ray_direction, bounding_volume, sigma_s, sigma_t, step_size):
    # 1. Intersection
    if not ray_intersect_bounding_volume(ray_origin, ray_direction, bounding_volume):
        return 0.0, 1.0

    radiance = 0.0
    total_transmittance = 1.0
    p = ray_origin
    
    # Pre-calculate phase function parameters
    # HG(a, cos_theta) = (1 - a^2) / (4 * pi * (1 + a^2 - 2*a*cos_theta)^(3/2))
    # Mixture: 0.7 * HG(-0.3) + 0.3 * HG(0.3)
    
    while p is inside bounding_volume:
        density = get_density(p)
        
        if density > 0:
            sample_sigma_s = sigma_s * density
            sample_sigma_t = sigma_t * density
            
            # Calculate phase function
            # cos_theta is dot product of ray_direction and light_direction
            cos_theta = dot(ray_direction, light_direction)
            hg_neg = heney_greenstein(-0.3, cos_theta)
            hg_pos = heney_greenstein(0.3, cos_theta)
            phase = 0.7 * hg_neg + 0.3 * hg_pos
            
            # Calculate inscatter
            # light_ray_transmittance is the transmittance from light to point p
            light_ray_transmittance = calculate_light_ray_transmittance(ray_origin, p, cos_theta)
            
            inscatter = emission + ambient + sun_light * phase * light_ray_transmittance
            
            # Scale by scattering coefficient
            inscatter *= sample_sigma_s
            
            # Calculate step transmittance
            transmittance = exp(-sample_sigma_t * step_size)
            
            # Frostbite Integration
            # Handle division by zero if sample_sigma_t is very small
            if sample_sigma_t > 1e-6:
                term = (inscatter - inscatter * transmittance) / sample_sigma_t
                radiance += total_transmittance * term
            else:
                # Limit case: if sigma_t -> 0, term -> inscatter * step_size
                radiance += total_transmittance * inscatter * step_size
                
            # Update total transmittance
            total_transmittance *= transmittance
            
            # Early termination
            if length(total_transmittance) <= 1e-3:
                total_transmittance = 0.0
                return radiance, total_transmittance
        
        # Step forward
        p += ray_direction * step_size
        
    return radiance, total_transmittance

def heney_greenstein(a, cos_theta):
    # Henyey-Greenstein phase function
    # Normalization factor 1/(4*pi) is often absorbed in light intensity or phase function definition
    # Here we assume standard definition without 1/(4*pi) if light intensity includes it, 
    # or include it if not. The source does not specify normalization.
    # Standard form: (1-a^2) / (4*pi*(1+a^2-2*a*cos_theta)^1.5)
    numerator = 1.0 - a * a
    denominator = 4.0 * 3.14159265359 * pow(1.0 + a * a - 2.0 * a * cos_theta, 1.5)
    return numerator / denominator

def calculate_light_ray_transmittance(ray_origin, point_p, cos_theta):
    # Placeholder for light ray calculation
    # This typically involves shadow mapping or ray marching towards the light
    # The source mentions "lightRay(org, p, cosTheta)"
    # Implementation depends on specific light setup (directional, point, etc.)
    # For directional light, this is often 1.0 if no shadow, or shadow map lookup
    return 1.0 # Simplified for implementation completeness
```

## Subtopics

### [Uniform Volume Ray Marching](12998-uniform-volume-ray-marching.md)
Uniform Volume Ray Marching is a rendering technique for participating media with constant opacity and density, using ray marching to estimate the integral of light scattering. It assumes a single light source and constant volume properties, allowing precomputation of attenuation factors. Forward ray marching is preferred over backward ray marching for uniform volumes because it allows for early termination when transmission becomes very small, optimizing performance.

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of steps along the view ray. Each step requires density lookup, phase function evaluation, and transmittance calculation.
- **Memory Complexity:** Low. Requires only scalar storage for radiance and transmittance per ray. No large buffers needed unless shadow maps or density volumes are stored.
- **Performance:** High computational cost due to per-pixel ray marching and multiple texture lookups (density, lighting) [S1, unofficial]. Early termination helps reduce average cost.
- **Strengths:** Real-time capable on GPU; handles isotropic media well; early termination optimizes performance for deep or dense volumes.
- **Limitations:** High computational cost; artifacts may arise from low-resolution shadow mapping or discretization [S1, unofficial]; limited to single scattering approximation.
- **When to use:** Real-time rendering of isotropic participating media where single scattering is sufficient and performance is critical.
- **When not to use:** When multiple scattering is required, or when high-quality variance-free results are needed for complex lighting (use Monte Carlo methods).

## Background
Ray marching is a popular method for calculating single scattering in isotropic media and airlight contributions [S1, unofficial]. It can be implemented on the GPU along view rays by drawing blended slices, looping in a pixel shader, or using shadow volumes [S1, unofficial]. The Frostbite integration scheme specifically optimizes the accumulation of radiance and transmittance for real-time engines.

## Sources
[S1] A Review On Light Shafts Rendering For Indoor Scenes, https://doi.org/10.5281/zenodo.1125510, fetched 2026-10-26 (unofficial)
[S2] al-ro/volumetrics, https://github.com/al-ro/volumetrics, fetched 2026-10-27 (unofficial)

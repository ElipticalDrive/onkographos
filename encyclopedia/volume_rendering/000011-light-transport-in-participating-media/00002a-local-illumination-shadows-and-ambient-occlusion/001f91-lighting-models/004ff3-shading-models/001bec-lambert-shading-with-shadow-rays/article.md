# Lambert Shading with Shadow Rays

Also called: Diffuse Surface Illumination with Shadows

## Overview
Lambert Shading with Shadow Rays is a local illumination technique for volume rendering that enhances the perception of surface shape and depth by combining Lambertian diffuse reflectance with binary shadow occlusion [S1, unofficial]. It computes diffuse illumination using the Lambertian reflectance model and enhances it with shadow rays to detect occlusion from light sources [S1, unofficial]. The method improves the perception of surface shape and depth compared to unshadowed rendering [S1, unofficial].

## How it works
**Inputs:**
- Volume scalar field data [S1, unofficial].
- Isosurface value ($uIsovalue$) [S1, unofficial].
- Domain bounds ($uDomainMin$, $uDomainMax$) [S1, unofficial].
- Step size for sampling ($uStepSize$) [S1, unofficial].
- Light direction vector ($lightDir$) [S1, unofficial].
- Shadow enable flag ($uEnableShadows$) [S1, unofficial].

**Outputs:**
- Final fragment color (diffuse + ambient + material color) [S1, unofficial].

**Data Structures:**
- The volume is accessed via a world-space sampling function $sampleDensityWorld(p)$ which returns the scalar density at position $p$ [S1, unofficial].
- Constants are passed via Uniform Buffer Objects (UBO) containing domain bounds, step size, isovalue, light angle, and shadow flags [S1, unofficial].

**Steps:**

1. **Normal Computation:**
   Compute the surface normal at the hit point $p$ using central differences [S1, unofficial]. The gradient is approximated by sampling the density field at offsets of $\pm h$ (where $h = uStepSize$) along each axis [S1, unofficial]. The normal is the normalized negative gradient:
   $$
   \begin{aligned}
   dx &= sampleDensityWorld(p + (h, 0, 0)) - sampleDensityWorld(p - (h, 0, 0)) \\
   dy &= sampleDensityWorld(p + (0, h, 0)) - sampleDensityWorld(p - (0, h, 0)) \\
   dz &= sampleDensityWorld(p + (0, 0, h)) - sampleDensityWorld(p - (0, 0, h)) \\
   \mathbf{n} &= \text{normalize}(-\mathbf{grad})
   \end{aligned}
   $$
   where $\mathbf{grad} = (dx, dy, dz)$ [S1, unofficial].

2. **Diffuse Lighting Term:**
   Calculate the Lambertian diffuse factor using the dot product of the surface normal $\mathbf{n}$ and the normalized light direction $\mathbf{L}$:
   $$
   \text{diffuse} = \max(\mathbf{n} \cdot \mathbf{L}, 0.0)
   $$
   [S1, unofficial].

3. **Shadow Ray Traversal:**
   If $uEnableShadows == 1$, cast a shadow ray from the hit point towards the light source [S1, unofficial].
   - Origin: The surface hit point.
   - Direction: $-\mathbf{L}$ (towards the light).
   - Traversal: Step along the ray with increment $uStepSize$.
   - Termination:
     - If the ray exits the domain bounds ($uDomainMin$ to $uDomainMax$), the point is lit (return 1.0) [S1, unofficial].
     - If the ray encounters a density value $\ge uIsovalue$ before exiting, the point is in shadow (return 0.0) [S1, unofficial].
   - Note: The implementation uses a fixed initial offset of $2.0 \times uStepSize$ to avoid self-intersection artifacts [S1, unofficial].

4. **Final Color Computation:**
   Combine the diffuse term with the shadow factor and material color [S1, unofficial]. If shadows are disabled, the shadow factor is 1.0 [S1, unofficial].
   $$
   \text{Color} = \text{MaterialColor} \times (\text{Ambient} + \text{Diffuse} \times \text{ShadowFactor})
   $$
   [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# vec3 represents a 3D vector type with x, y, z components
def compute_normal(p, step_size, sample_density_world):
    h = step_size
    dx = sample_density_world(p + vec3(h, 0.0, 0.0)) - sample_density_world(p - vec3(h, 0.0, 0.0))
    dy = sample_density_world(p + vec3(0.0, h, 0.0)) - sample_density_world(p - vec3(0.0, h, 0.0))
    dz = sample_density_world(p + vec3(0.0, 0.0, h)) - sample_density_world(p - vec3(0.0, 0.0, h))
    grad = vec3(dx, dy, dz)
    return normalize(-grad)

def trace_shadow_ray(origin, dir, step_size, domain_min, domain_max, isovalue, sample_density_world):
    t = 2.0 * step_size
    while True:
        p = origin + t * dir
        if p.x < domain_min.x or p.x > domain_max.x or \
           p.y < domain_min.y or p.y > domain_max.y or \
           p.z < domain_min.z or p.z > domain_max.z:
            return 1.0
        if sample_density_world(p) >= isovalue:
            return 0.0
        t += step_size

def shade_iso_point(p_hit, light_dir_world, step_size, domain_min, domain_max, 
                    isovalue, enable_shadows, sample_density_world, material_color, ambient):
    normal = compute_normal(p_hit, step_size, sample_density_world)
    diffuse = max(dot(normal, light_dir_world), 0.0)
    shadow_factor = 1.0
    if enable_shadows == 1:
        shadow_direction = -light_dir_world
        shadow_factor = trace_shadow_ray(p_hit, shadow_direction, step_size, 
                                         domain_min, domain_max, isovalue, sample_density_world)
    final_color = material_color * (ambient + diffuse * shadow_factor)
    return final_color
```

**Parameters:**
- $uLightAngle$: Controls the direction of the light source [S1, unofficial]. In the demo, it is set to $0.1$ [S1, unofficial].
- $uEnableShadows$: Integer flag (0 or 1) to toggle shadow ray tracing [S1, unofficial].
- $uStepSize$: Step size for central difference normal computation and shadow ray traversal [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Self-Shadowing:** Casting the shadow ray from exactly the hit point can cause the ray to immediately re-intersect the surface due to floating-point precision errors [S1, unofficial]. The implementation mitigates this by starting the shadow ray at an offset of $2.0 \times uStepSize$ [S1, unofficial].
- **Boundary Conditions:** Sampling outside the domain bounds must be handled to prevent memory access violations [S1, unofficial]. The implementation checks bounds explicitly in the traversal loop [S1, unofficial].

## Subtopics

### [Point Light Shading with Shadow Offset](2225-point-light-shading-with-shadow-offset.md)
This method computes direct diffuse illumination from a point light at a surface intersection point while mitigating self-shadowing artifacts through geometric biasing of the shadow ray origin. It differs from standard shadow ray casting by explicitly offsetting the ray origin along the surface normal based on the dot product of the incoming ray and the normal, ensuring the ray starts slightly above the surface rather than exactly on it.

### [Point Light Shading](3015-point-light-shading.md)
Point Light Shading is a local illumination model for volume rendering that computes shading intensity at a surface intersection point using a single point light source. It determines illumination strength via the dot product of the normalized light direction and the surface normal (gradient). Unlike sibling methods such as [Point Light Shading with Shadow Offset](2225-point-light-shading-with-shadow-offset.md) or its parent [Lambert Shading with Shadow Rays](1133-lambert-shading-with-shadow-rays.md), this approach prioritizes computational simplicity by relying on a single directional vector without shadow ray tracing.

## Operating characteristics
- Time and memory complexity: Not given in the sources.
- Measured performance: Not given in the sources.
- Strengths: Provides clear visual cues for depth and surface orientation through shadows, improving the perception of complex isosurface shapes [S1, unofficial].
- Limitations: Not given in the sources.
- When to use: Not given in the sources.
- When not to use: Not given in the sources.

## Background
This method is implemented in the context of GPU-based isosurface ray casting, specifically within the `scivis` library demo environment [S1, unofficial]. It serves as a foundational shading technique for visualizing scalar fields, enhancing the basic ray casting output with physically-inspired lighting cues [S1, unofficial].

## Sources
[S1] shalu-007-git/isosurface-ray-casting, https://github.com/shalu-007-git/isosurface-ray-casting, fetched 2026-10-26 (unofficial)

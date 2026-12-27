# Sphere Light Sampling with Multiple Strategies

Also called: getPixelColorWithSphereLightDBG

## Overview
This method calculates direct illumination from a spherical light source using Monte Carlo integration with multiple sampling strategies [S1, unofficial]. It estimates direct illumination by sampling directions or surface points on the light sphere, tracing rays to determine visibility, and accumulating radiance weighted by the chosen probability density function (PDF) and shading model [S1, unofficial].

## How it works
**Inputs:**
- Shading point $\mathbf{X}$ [S1, unofficial].
- Surface normal $\mathbf{n}$ at $\mathbf{X}$ [S1, unofficial].
- Light source: Sphere defined by center $\mathbf{C}$, radius $R$, and emitted radiance $L_i$ [S1, unofficial].
- Material properties: Diffuse albedo or Specular exponent (for Phong) [S1, unofficial].
- Sampling strategy `sampleMode` (enum: `Importance_Solid_Angle`, `Importance_Surface_Area`, `Uniform_Solid_Angle`, `Uniform_Hemisphere_Solid_Angle`, `Importance_Phong`, `Cosine_Weighted`) [S1, unofficial].
- Number of samples $N$ [S1, unofficial].
- View direction $\mathbf{v}$ (required for specular/Phong shading) [G].

**Outputs:**
- Accumulated direct radiance $L_r$ at $\mathbf{X}$ [S1, unofficial].

**Data Structures:**
- `Vector3`: 3D floating-point vector $(x, y, z)$ [G].
- `Color`: 3D floating-point vector representing RGB radiance [G].
- `Ray`: Origin $\mathbf{o}$, direction $\mathbf{d}$ [G].
- `Sphere`: Center $\mathbf{C}$, radius $R$, material properties [G].

**Steps:**

1.  **Calculate Geometric Parameters:**
    Compute the distance $d$ from the shading point $\mathbf{X}$ to the light center $\mathbf{C}$:
    $$ d = \|\mathbf{C} - \mathbf{X}\| $$
    Compute $\sin \theta_{\max}$ and $\cos \theta_{\max}$ defining the cone subtended by the light:
    $$ \sin \theta_{\max} = \frac{R}{d} $$
    $$ \cos \theta_{\max} = \sqrt{1 - \sin^2 \theta_{\max}} $$
    [S1, unofficial]

2.  **Sample Direction:**
    Generate a sample direction $\mathbf{l}$ towards the light sphere based on `sampleMode` [S1, unofficial]. The specific sampling function depends on the mode [S1, unofficial]. For modes requiring the cone angle, pass $\sin \theta_{\max}$ [S1, unofficial].

3.  **Find Intersection with Light:**
    Trace a ray from $\mathbf{X}$ in direction $\mathbf{l}$ to find the intersection point $\mathbf{P}_{light}$ on the light sphere. Let $t$ be the distance to this intersection [S1, unofficial]. If $t < \epsilon$ (where $\epsilon$ is a small epsilon, e.g., $10^{-9}$), the ray does not hit the light or is degenerate; discard this sample [S1, unofficial].

4.  **Shadow Check:**
    Trace a ray from the surface point $\mathbf{X}$ to the light sample point $\mathbf{P}_{light}$ [S1, unofficial]. To prevent self-intersection artifacts, offset the origin of the shadow ray by $\epsilon$ along the normal $\mathbf{n}$:
    $$ \mathbf{o}_{shadow} = \mathbf{X} + \epsilon \mathbf{n} $$
    Trace this ray against scene geometry. If an intersection occurs at distance $t_{near}$ such that $t_{near}^2 < d^2$, the point is in shadow [S1, unofficial]. Set boolean `inShadow` to `true`; otherwise `false` [S1, unofficial].

5.  **Compute Shading Terms:**
    - Light direction: $\mathbf{l} = (\mathbf{P}_{light} - \mathbf{X}) / \|\mathbf{P}_{light} - \mathbf{X}\|$ [S1, unofficial].
    - Incident angle cosine: $\cos \theta_i = \text{clamp}(\mathbf{l} \cdot \mathbf{n})$ [S1, unofficial].
    - Light surface normal: $\mathbf{n}_L = (\mathbf{P}_{light} - \mathbf{C}) / R$ [S1, unofficial].
    - Outgoing angle cosine: $\cos \theta_o = \text{clamp}(-\mathbf{n}_L \cdot \mathbf{l})$ [S1, unofficial].
    - BRDF: For Diffuse, $\text{brdf} = \frac{1}{\pi}$ [S1, unofficial]. For Specular (Phong), compute $\text{temp} = \mathbf{v} \cdot \mathbf{l}$ and $\text{brdf} = \text{pow}(-\text{temp}, \text{exponent}) \cdot \frac{\text{exponent} + 2}{2 \pi}$ [S1, unofficial].

6.  **Accumulate Radiance:**
    Initialize $L_r = 0$. For each sample $i$ from $1$ to $N$:
    
    - **Importance_Solid_Angle:**
      $$ \text{pdf} = 2 \pi (1 - \cos \theta_{\max}) $$
      [S1, unofficial]
      
    - **Importance_Surface_Area:**
      $$ \text{Area} = \frac{2 \pi (1 - \sin \theta_{\max}) R^2}{d^2} $$
      [S1, unofficial]
      
    - **Uniform_Solid_Angle:**
      $$ \text{pdf} = \frac{1}{4 \pi} $$
      [S1, unofficial]
      
    - **Uniform_Hemisphere_Solid_Angle:**
      $$ \text{pdf} = \frac{1}{2 \pi} $$
      [S1, unofficial]
      
    - **Importance_Phong:**
      [S1, unofficial]
      
    - **Cosine_Weighted:**
      [S1, unofficial]

    Apply the accumulation formula for the selected `sampleMode` [S1, unofficial].

7.  **Average:**
    $$ L_r = \frac{L_r}{N} $$
    [S1, unofficial]

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

class Vector3:
    def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
    def __sub__(self, o): return Vector3(self.x-o.x, self.y-o.y, self.z-o.z)
    def __add__(self, o): return Vector3(self.x+o.x, self.y+o.y, self.z+o.z)
    def __mul__(self, s): return Vector3(self.x*s, self.y*s, self.z*s)
    def __truediv__(self, s): return Vector3(self.x/s, self.y/s, self.z/s)
    def __rmul__(self, s): return self * s
    def __neg__(self): return Vector3(-self.x, -self.y, -self.z)
    def dot(self, o): return self.x*o.x + self.y*o.y + self.z*o.z
    def norm(self): return math.sqrt(self.x**2 + self.y**2 + self.z**2)
    def normalized(self): 
        n = self.norm()
        return Vector3(self.x/n, self.y/n, self.z/n) if n > 1e-12 else Vector3(0,0,0)

class Color(Vector3): pass
class Ray:
    def __init__(self, origin, direction): self.origin, self.direction = origin, direction
class Sphere:
    def __init__(self, center, radius, color): self.center, self.radius, self.color = center, radius, color
class Material:
    def __init__(self, type, exponent): self.type, self.exponent = type, exponent
class SampleMode:
    Importance_Solid_Angle = 0
    Importance_Surface_Area = 1
    Uniform_Solid_Angle = 2
    Uniform_Hemisphere_Solid_Angle = 3
    Importance_Phong = 4
    Cosine_Weighted = 5

def trace_ray_intersect_sphere(ray, sphere):
    oc = ray.origin - sphere.center
    b = oc.dot(ray.direction)
    c = oc.dot(oc) - sphere.radius**2
    disc = b**2 - c
    if disc < 0: return None
    sq = math.sqrt(disc)
    t = -b - sq
    if t < 1e-9: t = -b + sq
    return t if t >= 1e-9 else None

def trace_scene_intersection(ray):
    # Sources do not provide scene intersection logic; implement via acceleration structure [G].
    return None

def get_sample_direction(X, normal, light_sphere, mode, sin_theta_max):
    u1, u2 = random.random(), random.random()
    if mode == SampleMode.Uniform_Solid_Angle:
        z = 1.0 - 2.0 * u1
        r = math.sqrt(max(0.0, 1.0 - z**2))
        theta = 2.0 * math.pi * u2
        return Vector3(r * math.cos(theta), r * math.sin(theta), z)
    elif mode == SampleMode.Uniform_Hemisphere_Solid_Angle:
        z = 1.0 - u1
        r = math.sqrt(u1)
        theta = 2.0 * math.pi * u2
        return Vector3(r * math.cos(theta), r * math.sin(theta), z)
    elif mode == SampleMode.Importance_Solid_Angle:
        z = 1.0 - u1 * (1.0 - math.sqrt(max(0.0, 1.0 - sin_theta_max**2)))
        r = math.sqrt(max(0.0, 1.0 - z**2))
        theta = 2.0 * math.pi * u2
        return Vector3(r * math.cos(theta), r * math.sin(theta), z)
    elif mode == SampleMode.Importance_Surface_Area:
        # Exact sampling PDF for surface area not given in the sources [G].
        phi = 2.0 * math.pi * u1
        cos_theta = 1.0 - u2 * sin_theta_max
        sin_theta = math.sqrt(max(0.0, 1.0 - cos_theta**2))
        return Vector3(sin_theta * math.cos(phi), sin_theta * math.sin(phi), cos_theta)
    elif mode == SampleMode.Importance_Phong:
        # Sampling logic for Importance_Phong not given in the sources [G].
        return Vector3(0, 0, 1)
    elif mode == SampleMode.Cosine_Weighted:
        z = math.sqrt(max(0.0, 1.0 - u1))
        r = math.sqrt(u1)
        theta = 2.0 * math.pi * u2
        return Vector3(r * math.cos(theta), r * math.sin(theta), z)
    return Vector3(0, 0, 1)

def sphere_light_sampling(X, normal, light_sphere, material, sample_mode, view_dir, N):
    C = light_sphere.center
    R = light_sphere.radius
    Li = light_sphere.color
    d_vec = C - X
    d = d_vec.norm()
    sin_theta_max = R / d
    cos_theta_max = math.sqrt(max(0.0, 1.0 - sin_theta_max**2))
    L_r = Color(0.0, 0.0, 0.0)
    for _ in range(N):
        l_dir = get_sample_direction(X, normal, light_sphere, sample_mode, sin_theta_max)
        t = trace_ray_intersect_sphere(Ray(X, l_dir), light_sphere)
        if t is None: continue
        P_light = X + l_dir * t
        shadow_origin = X + normal * 1e-9
        shadow_t = trace_scene_intersection(Ray(shadow_origin, l_dir))
        in_shadow = shadow_t is not None and shadow_t**2 < d**2
        l_vec = (P_light - X).normalized()
        cos_theta_i = max(0.0, l_vec.dot(normal))
        n_L = (P_light - C).normalized()
        cos_theta_o = max(0.0, n_L.dot(-l_vec))
        mat_type = material.type
        exponent = material.exponent
        if mat_type == "DIFFUSE":
            brdf = 1.0 / math.pi
        elif mat_type == "SPECULAR":
            temp = view_dir.dot(l_vec)
            brdf = (-temp)**exponent * (exponent + 2) / (2.0 * math.pi)
        else:
            brdf = 0.0
        if sample_mode == SampleMode.Importance_Solid_Angle:
            pdf = 2.0 * math.pi * (1.0 - cos_theta_max)
            term = Li * (1.0 - in_shadow) * cos_theta_i * cos_theta_o * brdf
            L_r += term / pdf
        elif sample_mode == SampleMode.Importance_Surface_Area:
            Area = 2.0 * math.pi * (1.0 - sin_theta_max) * (R**2) / (d**2)
            term = Li * (1.0 - in_shadow) * cos_theta_i * cos_theta_o * Area * brdf
            L_r += term
        elif sample_mode == SampleMode.Uniform_Solid_Angle:
            term = Li * (1.0 - in_shadow) * cos_theta_i * brdf
            L_r += term * 4.0 * math.pi
        elif sample_mode == SampleMode.Uniform_Hemisphere_Solid_Angle:
            term = Li * (1.0 - in_shadow) * cos_theta_i * brdf
            L_r += term * 2.0 * math.pi
        elif sample_mode == SampleMode.Importance_Phong:
            term = Li * (1.0 - in_shadow) * cos_theta_i
            L_r += term
        elif sample_mode == SampleMode.Cosine_Weighted:
            term = Li * (1.0 - in_shadow) * brdf
            L_r += term
    L_r = L_r / N
    return L_r
```

## Subtopics

### [Importance Sampling for Sphere Surface Area](2223-importance-sampling-for-sphere-surface-area.md)
Estimates direct illumination by sampling points on the visible surface area of the light sphere, with a PDF proportional to the projected area. Unlike [Sphere Light Shading with Importance Solid Angle Sampling](2236-sphere-light-shading-with-importance-solid-angle-sampling.md) which samples the solid angle, this method samples physical surface points directly, requiring a geometric correction factor in the estimator to account for the varying projected area relative to the viewing direction. Choose this when the light's surface area distribution is more uniform than the solid angle distribution from the shading point's perspective.

### [Sphere Light Shading with Importance Solid Angle Sampling](2236-sphere-light-shading-with-importance-solid-angle-sampling.md)
Estimates direct illumination using Monte Carlo integration over the solid angle subtended by the light. It samples directions uniformly within the cone defined by the light's extent at the shading point. It is a specific strategy within the broader [Sphere Light Sampling with Multiple Strategies](2207-sphere-light-sampling-with-multiple-strategies.md) framework [G]. Choose this for efficient direct lighting estimation from spherical lights where the light is fully visible or partially occluded, reducing variance compared to uniform sampling [G].

### [EquiAngular Sampling](2272-equiangular-sampling.md)
EquiAngular sampling importance samples the geometry term between a vertex and positions on a ray by sampling propagation distance proportional to the inverse squared length of the connecting edge. It minimizes variance when sampling direct lighting from point or small spherical lights in participating media, particularly when the light is partially occluded or when standard Next-Event Estimation (NEE) produces high noise due to the $1/r^2$ singularity. Unlike uniform solid angle or surface area sampling, it distributes samples uniformly in the angular domain subtended by the light, making it effective for single scattering scenarios.

### [Importance Sampling of Procedural Skies using Marginal and Conditional CDFs](17503-importance-sampling-of-procedural-skies-using-marginal-and-c.md)
This method reduces variance and computation time when sampling directions for a procedural sky (modeled as a spherical light source) by concentrating samples in luminous regions, such as the sun, rather than using uniform sphere sampling. It achieves this by discretizing the sky's luminosity into 2D and 1D textures representing conditional and marginal probability distributions, allowing for efficient rejection-free sampling via inverse transform sampling. Unlike [Importance Sampling for Sphere Surface Area](2223-importance-sampling-for-sphere-surface-area.md) which focuses on geometric surface area, or [Sphere Light Shading with Importance Solid Angle Sampling](2236-sphere-light-shading-with-importance-solid-angle-sampling.md) which may use analytical approximations, this method relies on pre-integrated numerical CDFs derived directly from the procedural sky's color data.

### Sphere Light Shading with Uniform Solid Angle Sampling
The evidence contains a discrepancy regarding this variant: the main notes define `Uniform_Solid_Angle` as sampling uniformly over the full $4\pi$ solid angle [S1, unofficial], while the minor variant notes explicitly define it as sampling uniformly over the hemisphere above the surface [S1, unofficial]. The code implements `Uniform_Solid_Angle` with a $4\pi$ PDF multiplier [S1, unofficial], and provides a separate `Uniform_Hemisphere_Solid_Angle` case with a $2\pi$ multiplier [S1, unofficial]. The hemisphere variant estimates direct illumination by sampling uniformly over the hemisphere, traces a ray, and if it hits the light, computes shadow and updates the estimator: $L_r += f_r L_i (1 - \text{inShadow}) \cos \theta_i 2\pi$ [S1, unofficial]. The PDF is $1/2\pi$ [S1, unofficial]. This is a simpler, less efficient alternative to importance sampling strategies, useful for debugging or when the light covers a large portion of the hemisphere [G].

## Operating characteristics
- **Time Complexity:** $O(N \cdot C)$, where $N$ is the number of samples and $C$ is the cost of ray intersection tests (shadow and light intersection) [G].
- **Memory Complexity:** $O(1)$ auxiliary memory per sample [G].
- **Strengths:** Flexible framework supporting multiple sampling heuristics; handles spherical lights explicitly; integrates with standard path tracing pipelines [G].
- **Limitations:** Requires explicit light geometry (sphere); shadow ray costs add up; self-intersection artifacts require careful offsetting [S1, unofficial].
- **When to Use:** Direct lighting from spherical lights in participating media or on surfaces [G].
- **When Not to Use:** For area lights that are not spherical, or when using environment maps without spherical light approximation [G].

## Background
The method originates from the `VolumeSingleScattering` project by WangYue (2016), which implements various sampling strategies for spherical lights in the context of volume rendering and path tracing [S1, unofficial]. The codebase includes specific implementations for Importance Solid Angle, Importance Surface Area, Uniform Solid Angle, and others, demonstrating the practical application of these Monte Carlo estimators in a ray tracer [S1, unofficial].

## Sources
[S1] wangyuehi/VolumeSingleScattering, https://github.com/wangyuehi/VolumeSingleScattering, fetched 2026-10-26 (unofficial)

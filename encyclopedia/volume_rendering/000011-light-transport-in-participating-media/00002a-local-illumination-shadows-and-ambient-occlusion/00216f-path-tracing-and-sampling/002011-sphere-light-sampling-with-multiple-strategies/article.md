# Sphere Light Sampling with Multiple Strategies

Also called: getPixelColorWithSphereLightDBG

## Overview
This method estimates direct illumination from a spherical light source using Monte Carlo integration with various sampling strategies, including Importance Solid Angle, Importance Surface Area, Uniform Solid Angle, Uniform Hemisphere Solid Angle, Importance Phong, and Cosine Weighted [S1, unofficial]. It calculates the radiance contribution by sampling directions or points on the light sphere, performing shadow checks, and applying a specific probability density function (PDF) or geometric correction factor based on the chosen strategy [S1, unofficial].

## How it works
**Inputs:**
- Shading point $\mathbf{X}$ [S1, unofficial].
- Surface normal $\mathbf{n}$ at $\mathbf{X}$ [S1, unofficial].
- Light source: a sphere defined by center $\mathbf{C}$, radius $R$, and emitted radiance $L_i$ [S1, unofficial].
- Sampling strategy `sampleMode` (enum: `Importance_Solid_Angle`, `Importance_Surface_Area`, `Uniform_Solid_Angle`, `Uniform_Hemisphere_Solid_Angle`, `Importance_Phong`, `Cosine_Weighted`) [S1, unofficial].
- Number of samples $N$ [S1, unofficial].
- Material properties: `material` type (`DIFFUSE`, `SPECULAR`) and Phong exponent (if applicable) [S1, unofficial].
- Outgoing direction $\mathbf{v}$ for specular BRDF evaluation [G].

**Outputs:**
- Estimated direct radiance $L_r$ at point $\mathbf{X}$ [S1, unofficial].

**Data Structures:**
- `Vector3`: 3D floating-point vector $(x, y, z)$ [G].
- `Color`: 3D floating-point vector representing RGB radiance [G].
- `Ray`: Origin $\mathbf{o}$, direction $\mathbf{d}$ [G].
- `Sphere`: Center $\mathbf{C}$, radius $R$, radiance $L_i$, exponent (for specular) [S1, unofficial].

**Steps:**

1.  **Calculate Geometry:**
    Compute the vector from the shading point to the light center: $\mathbf{d}_{XC} = \mathbf{C} - \mathbf{X}$ [S1, unofficial].
    Compute the distance: $D = \|\mathbf{d}_{XC}\|$ [S1, unofficial].
    If $D \le \epsilon$ (where $\epsilon$ is a small epsilon, e.g., $10^{-9}$), return zero radiance or handle as inside the light [G].
    Compute $\sin\theta_{max} = R / D$ [S1, unofficial].
    Compute $\cos\theta_{max} = \sqrt{1 - \sin^2\theta_{max}}$ [S1, unofficial].

2.  **Sample Direction:**
    Call `get_sample_direction` to obtain a sample direction $\mathbf{l}$ and potentially a surface normal $\mathbf{n}_L$ on the light sphere (depending on the mode) [S1, unofficial].
    - For `Importance_Solid_Angle`, `Importance_Surface_Area`, `Importance_Phong`: The direction points towards the visible disk of the sphere [S1, unofficial].
    - For `Uniform_Solid_Angle`: The direction is uniform over the full $4\pi$ sphere [S1, unofficial].
    - For `Uniform_Hemisphere_Solid_Angle`: The direction is uniform over the hemisphere defined by the surface normal [S1, unofficial].
    - For `Cosine_Weighted`: The sampling direction is determined by the specific helper function [S1, unofficial].

3.  **Trace to Light:**
    Construct a ray $\mathbf{r}_{light}$ from $\mathbf{X}$ in direction $\mathbf{l}$ [S1, unofficial].
    Find the intersection distance $t$ to the light sphere [S1, unofficial].
    If $t \le \epsilon$, the sample missed the light. Contribution is 0 for that sample [S1, unofficial].

4.  **Shadow Check:**
    Construct a shadow ray $\mathbf{r}_{shadow}$ from $\mathbf{X}$ to the intersection point on the light sphere $\mathbf{P}_L = \mathbf{X} + t \mathbf{l}$ [S1, unofficial].
    Offset the origin of $\mathbf{r}_{shadow}$ by $\epsilon \mathbf{n}$ to prevent self-intersection artifacts [S1, unofficial].
    Trace $\mathbf{r}_{shadow}$ against the scene geometry [S1, unofficial].
    If an intersection occurs at distance $t_{near}$ such that $t_{near}^2 < D^2$, the point is in shadow. Set `in_shadow = True`. Otherwise, `in_shadow = False` [S1, unofficial].

5.  **Calculate Angles and BRDF:**
    Compute the incident direction $\mathbf{l}_{dir} = \mathbf{P}_L - \mathbf{X}$ normalized [S1, unofficial].
    Compute $\cos\theta_i = \max(0, \mathbf{l}_{dir} \cdot \mathbf{n})$ [S1, unofficial].
    Compute $\cos\theta_o$:
    - For `Importance_Surface_Area`: $\cos\theta_o = \max(0, -\mathbf{n}_L \cdot \mathbf{l}_{dir})$, where $\mathbf{n}_L$ is the normal at the hit point on the light sphere [S1, unofficial].
    - For other modes, $\cos\theta_o$ is typically 1 or not used in the same way [G].
    Compute BRDF $f_r$:
    - If `material == DIFFUSE`: $f_r = \frac{1}{\pi}$ [S1, unofficial].
    - If `material == SPECULAR` (Phong): Let $\text{temp} = \mathbf{v} \cdot \mathbf{l}_{dir}$, where $\mathbf{v}$ is the outgoing/view direction. Then $f_r = \frac{\text{exponent} + 2}{2\pi} (-\text{temp})^{\text{exponent}}$ [S1, unofficial].

6.  **Accumulate Radiance:**
    Initialize $L_r = 0$.
    For each of the $N$ samples:
    - Get sample direction $\mathbf{l}$, hit distance $t$, shadow status `in_shadow`.
    - If light is hit and not in shadow (`not in_shadow`):
      - Calculate contribution based on `sample_mode`:
        - `Importance_Solid_Angle`: Uses PDF constant $p = 2\pi (1 - \cos\theta_{max})$. Estimator: $L_r += L_i \cdot \cos\theta_i \cdot f_r / p$ [S1, unofficial].
        - `Importance_Surface_Area`: $L_r += L_i \cdot (1 - \text{in\_shadow}) \cdot \cos\theta_i \cdot \cos\theta_o \cdot \text{Area} \cdot f_r$, where $\text{Area} = \frac{2\pi (1 - \sin\theta_{max}) R^2}{D^2}$ [S1, unofficial].
        - `Uniform_Solid_Angle`: $L_r += f_r \cdot L_i \cdot (1 - \text{in\_shadow}) \cdot \cos\theta_i \cdot 4\pi$ [S1, unofficial].
        - `Uniform_Hemisphere_Solid_Angle`: $L_r += f_r \cdot L_i \cdot (1 - \text{in\_shadow}) \cdot \cos\theta_i \cdot 2\pi$ [S1, unofficial].
        - `Importance_Phong`: $L_r += L_i \cdot (1 - \text{in\_shadow}) \cdot \cos\theta_i$ [S1, unofficial].
        - `Cosine_Weighted`: $L_r += L_i \cdot (1 - \text{in\_shadow}) \cdot f_r$ [S1, unofficial].
    - Average the result: $L_r = \frac{1}{N} \sum L_r$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def sphere_light_sampling(X, normal, sphere_center, sphere_radius, L_i, sample_mode, N, material, exponent, outgoing):
    d_XC = [sphere_center[i] - X[i] for i in range(3)]
    D = math.sqrt(sum(x**2 for x in d_XC))
    
    if D <= 1e-9:
        return [0.0, 0.0, 0.0]
    
    sin_theta_max = sphere_radius / D
    cos_theta_max = math.sqrt(1.0 - sin_theta_max**2)
    
    L_r_accum = [0.0, 0.0, 0.0]
    
    for _ in range(N):
        l, n_L = get_sample_direction(X, sphere_center, sample_mode, normal, sin_theta_max)
        
        # Analytical ray-sphere intersection for light
        oc = [sphere_center[i] - X[i] for i in range(3)]
        t = math.fsum(oc[i]*l[i] for i in range(3)) - math.sqrt(max(0.0, sphere_radius**2 - math.fsum(oc[i]**2 for i in range(3)) + math.fsum(oc[i]*l[i] for i in range(3))**2))
        
        if t <= 1e-9:
            continue
            
        # Shadow check
        shadow_origin = [X[i] + normal[i] * 1e-9 for i in range(3)]
        # Scene intersection is external; returns t_near or None
        t_near = None  # scene_intersect(shadow_origin, l)
        
        in_shadow = False
        if t_near is not None and t_near**2 < D**2:
            in_shadow = True
            
        if in_shadow:
            continue
            
        l_dir = l
        cos_theta_i = max(0.0, sum(l_dir[i] * normal[i] for i in range(3)))
        
        cos_theta_o = 1.0
        if sample_mode == "Importance_Surface_Area" and n_L is not None:
            cos_theta_o = max(0.0, -sum(n_L[i] * l_dir[i] for i in range(3)))
            
        if material == "DIFFUSE":
            brdf = 1.0 / math.pi
        elif material == "SPECULAR":
            temp = sum(outgoing[i] * l_dir[i] for i in range(3))
            brdf = ((exponent + 2) / (2 * math.pi)) * ((-temp) ** exponent)
        else:
            brdf = 0.0
            
        if sample_mode == "Importance_Solid_Angle":
            pdf = 2 * math.pi * (1 - cos_theta_max)
            L_r_accum = [L_r_accum[i] + L_i[i] * cos_theta_i * brdf / pdf for i in range(3)]
        elif sample_mode == "Importance_Surface_Area":
            Area = 2 * math.pi * (1 - sin_theta_max) * sphere_radius**2 / D**2
            L_r_accum = [L_r_accum[i] + L_i[i] * cos_theta_i * cos_theta_o * Area * brdf for i in range(3)]
        elif sample_mode == "Uniform_Solid_Angle":
            L_r_accum = [L_r_accum[i] + brdf * L_i[i] * cos_theta_i * 4 * math.pi for i in range(3)]
        elif sample_mode == "Uniform_Hemisphere_Solid_Angle":
            L_r_accum = [L_r_accum[i] + brdf * L_i[i] * cos_theta_i * 2 * math.pi for i in range(3)]
        elif sample_mode == "Importance_Phong":
            L_r_accum = [L_r_accum[i] + L_i[i] * cos_theta_i for i in range(3)]
        elif sample_mode == "Cosine_Weighted":
            L_r_accum = [L_r_accum[i] + L_i[i] * brdf for i in range(3)]
            
    L_r = [x / N for x in L_r_accum]
    return L_r

def get_sample_direction(X, sphere_center, mode, normal, sin_theta_max):
    # Returns (direction, light_normal)
    if mode == "Uniform_Solid_Angle":
        return uniform_sphere_sample(normal), None
    elif mode == "Uniform_Hemisphere_Solid_Angle":
        return uniform_hemisphere_sample(normal), None
    else:
        # Importance modes sample towards the light cone
        d_XC = [sphere_center[i] - X[i] for i in range(3)]
        dist = math.sqrt(sum(x**2 for x in d_XC))
        l = [d_XC[i] / dist for i in range(3)]
        # Light normal at intersection (approximated as pointing to center)
        n_L = [-l[i] for i in range(3)]
        return l, n_L

def uniform_sphere_sample(normal):
    # Standard uniform sampling on unit sphere, transformed to local frame
    eta1 = random.random()
    eta2 = random.random()
    z = 1.0 - 2.0 * eta1
    r = math.sqrt(max(0.0, 1.0 - z**2))
    theta = 2.0 * math.pi * eta2
    x, y, z = r * math.cos(theta), r * math.sin(theta), z
    V, W = create_coordinate_system(normal)
    l = [V[i]*x + W[i]*y + normal[i]*z for i in range(3)]
    return l

def uniform_hemisphere_sample(normal):
    eta1 = random.random()
    eta2 = random.random()
    z = eta1
    r = math.sqrt(max(0.0, 1.0 - z**2))
    theta = 2.0 * math.pi * eta2
    x, y, z = r * math.cos(theta), r * math.sin(theta), z
    V, W = create_coordinate_system(normal)
    l = [V[i]*x + W[i]*y + normal[i]*z for i in range(3)]
    return l

def create_coordinate_system(normal):
    if abs(normal[0]) > abs(normal[1]) and abs(normal[0]) > abs(normal[2]):
        V = [0, 1, 0]
    else:
        V = [1, 0, 0]
    W = [normal[1]*V[2] - normal[2]*V[1], normal[2]*V[0] - normal[0]*V[2], normal[0]*V[1] - normal[1]*V[0]]
    v_len = math.sqrt(sum(v**2 for v in V))
    w_len = math.sqrt(sum(w**2 for w in W))
    V = [v/v_len for v in V]
    W = [w/w_len for w in W]
    return V, W
```

## Subtopics

### [Importance Sampling for Sphere Surface Area](2223-importance-sampling-for-sphere-surface-area.md)
Estimates direct illumination by sampling points on the physical surface area of the sphere. The PDF is proportional to the surface area. It requires a geometric correction factor (the `Area` term in the estimator) to account for the varying projected area relative to the viewing direction. Choose this when the light's surface properties (e.g., emissive texture) are important or when the light is large and close [G].

### [Sphere Light Shading with Importance Solid Angle Sampling](2236-sphere-light-shading-with-importance-solid-angle-sampling.md)
Samples directions uniformly within the cone subtended by the light. The PDF is $2\pi(1-\cos\theta_{max})$. It is efficient for large lights and avoids the $1/r^2$ singularity by sampling the solid angle directly. Choose this for standard direct lighting estimation where the light is a significant portion of the view [G].

### [EquiAngular Sampling](2272-equiangular-sampling.md)
Samples propagation distance proportional to the inverse squared length of the connecting edge, distributing samples uniformly in the angular domain. It minimizes variance for point or small spherical lights, especially when partially occluded. Unlike uniform solid angle, it handles the $1/r^2$ singularity better.

### [Importance Sampling of Procedural Skies using Marginal and Conditional CDFs](17503-importance-sampling-of-procedural-skies-using-marginal-and-c.md)
Reduces variance for procedural skies by sampling luminous regions (like the sun) using pre-integrated CDFs. It is more efficient than uniform sphere sampling for complex sky models.

## Operating characteristics
- **Time Complexity:** $O(N \cdot K)$, where $N$ is the number of samples and $K$ is the cost of ray intersection tests (shadow ray + light ray) [G].
- **Memory Complexity:** $O(1)$ auxiliary memory per sample [G].
- **Strengths:** Supports multiple sampling strategies to optimize for different light sizes and occlusion scenarios. Importance sampling reduces variance for large lights [G].
- **Limitations:** Uniform sampling is inefficient for small lights (high variance). Shadow ray tracing adds significant cost. Self-intersection artifacts require careful offsetting [S1, unofficial].
- **When to use:** Direct lighting estimation in path tracing. Use Importance Solid Angle for large lights, Uniform for small/distant lights (if N is high), or Importance Surface Area for textured lights [G].

## Background
Originated in the context of ray tracing implementations for direct lighting estimation, specifically in codebases like `VolumeSingleScattering` by WangYue (2016) [S1, unofficial]. It is part of a broader effort to efficiently compute direct illumination in participating media and on surfaces within ray tracers [G].

## Sources
[S1] wangyuehi/VolumeSingleScattering, https://github.com/wangyuehi/VolumeSingleScattering, fetched 2026-10-26 (unofficial)

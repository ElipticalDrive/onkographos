# Volume Single Scattering (Uniform Ray Marching with Point Light Background)

Also called: Single Scattering Event Simulation

## Overview
This method simulates a single scattering event for camera rays intersecting a participating medium, addressing the absence of explicit surface geometry by treating the volume as the primary light source [S1, unofficial]. It differs from its parent [Volume Single Scattering (Monte Carlo with Point Light)](2293-volume-single-scattering-monte-carlo-with-point-light.md) by using deterministic uniform ray marching with a fixed step size rather than stochastic Monte Carlo integration [S1, unofficial]. It specifically models the background radiance using a point light model (or sphere light model) to compute the illumination at scattering points, rather than a generic surface object color [S2, unofficial].

## How it works
**Inputs:**
- Ray origin $\mathbf{o}$ and direction $\mathbf{d}$.
- Volume definition: bounding box, extinction coefficient $\sigma_t$ (assumed homogeneous for transmittance calculation in the reference implementation [S2, unofficial]), and maximum extinction coefficient $\sigma_{max}$ [S1, unofficial].
- Light source definition: Point light or Sphere light parameters (position, color/radiance, radius if sphere) [S2, unofficial].
- Scene objects (for background intersection if ray misses volume) [S2, unofficial].

**Outputs:**
- Radiance $L_o$ for the pixel.

**Data Structures:**
- `Ray`: struct with `origin` (Vector3), `direction` (Vector3).
- `Volume`: struct with `bounding_box` (AABB), `sigma_t` (float), `sigma_max` (float).
- `Light`: struct with `type` (enum: POINT, SPHERE), `position` (Vector3), `color` (Color/Vector3), `radius` (float, if sphere).
- `Object`: struct with `intersect(Ray)` method returning distance $t$ or -1.

**Steps:**

1.  **Volume Intersection Test:**
    Perform an intersection test of the ray against the volume's bounding box.
    - If the ray does not intersect the bounding box, compute the background radiance by intersecting the ray against scene objects (using the light function) and return it [S1, unofficial].
    - If the ray intersects, calculate the entry point $\mathbf{x}_{entry}$ and exit point $\mathbf{x}_{exit}$ along the ray [S1, unofficial]. Let $t_{max}$ be the distance to $\mathbf{x}_{exit}$ [S2, unofficial].

2.  **Background Transmittance and Initial Radiance:**
    Calculate the transmittance from the ray origin to the exit point $\mathbf{x}_{exit}$ through the volume. Assuming homogeneous volume for this calculation as per the source implementation:
    $$ T_{eye \to exit} = e^{-\sigma_t \cdot t_{max}} $$
    Calculate the background radiance $L_{bg}$ at $\mathbf{x}_{exit}$ using the light function (Point or Sphere) [S2, unofficial]:
    $$ L_{bg} = \text{getLightRadiance}(\text{Light}, \mathbf{x}_{exit}, \mathbf{d}) $$
    Initialize the accumulated radiance $L_i$:
    $$ L_i = L_{bg} \cdot T_{eye \to exit} $$

3.  **Ray Marching Loop:**
    March along the ray from $\mathbf{x}_{entry}$ to $\mathbf{x}_{exit}$ with a fixed step size $\Delta s$ [S1, unofficial].
    For each step $k$ from $0$ to $N$ (where $N \cdot \Delta s \approx t_{max}$):
    - Let current position be $\mathbf{x}_k = \mathbf{o} + (\mathbf{x}_{entry} - \mathbf{o} + k \cdot \Delta s \cdot \mathbf{d})$.
    - Let distance from eye to $\mathbf{x}_k$ be $t_{march}$ [S2, unofficial].
    - Calculate transmittance from the eye to $\mathbf{x}_k$:
      $$ T_{eye \to k} = e^{-\sigma_t \cdot t_{march}} $$
    - Determine the scattering point. The scattering point is designated as the point along the ray where the cumulative extinction coefficient exceeds $\sigma_{max}$ [S1, unofficial]. In the uniform marching context, this is often implemented by selecting a specific step or using a probabilistic check based on $\sigma_t \cdot \Delta s$. The source notes indicate the marching continues until this condition is met [S1, unofficial]. For the purpose of accumulation in the "Uniform Ray Marching" variant described in [S2, unofficial], the loop accumulates contributions at each step, or selects one step as the scattering event. Given the alias "Single Scattering Event Simulation" and the description in [S1, unofficial], we assume one scattering event is simulated per ray.
    
    *Clarification on Implementation Strategy:*
    Source [S1, unofficial] states: "The ray marching continues until a point in the volume is reached where the probability of the ray being scattered... is sufficiently high. This point is designated as the scattering point."
    Source [S2, unofficial] shows a loop structure but also calculates `transmittanceFromLight` and `Le` inside the loop. However, the alias "Single Scattering Event" and the text in [S1, unofficial] strongly imply a single event per ray. The "Uniform Ray Marching" with "Point Light Background" typically refers to the technique where the scattering point is determined by the cumulative extinction threshold.
    
    Let's refine the step based on [S1, unofficial] and [S2, unofficial] combined:
    The method simulates *one* single scattering event.
    1. Find scattering point $\mathbf{x}_s$ along the ray such that $\int_{0}^{t_s} \sigma_t dt' \ge \sigma_{max}$ [S1, unofficial]. For homogeneous volume, $t_s = \sigma_{max} / \sigma_t$. If $t_s > t_{max}$, the ray exits without scattering (contribution is just background transmittance).
    2. If $t_s \le t_{max}$:
       - Calculate transmittance from eye to scattering point: $T_{eye \to s} = e^{-\sigma_t \cdot t_s}$.
       - Calculate radiance from light to scattering point $L_{light}$. This requires finding the intersection of the ray from $\mathbf{x}_s$ to the light source with the volume.
         - For Point Light at $\mathbf{l}$: Direction $\mathbf{d}_l = \mathbf{l} - \mathbf{x}_s$. Distance $t_l = \|\mathbf{l} - \mathbf{x}_s\|$.
         - Transmittance from scattering point to light: $T_{s \to l} = e^{-\sigma_t \cdot t_l}$ [S2, unofficial].
         - Light contribution $L_{in}$ at $\mathbf{x}_s$ from the light source (Point or Sphere) [S2, unofficial].
       - The scattered radiance is:
         $$ L_{scatter} = L_{in} \cdot T_{s \to l} \cdot \sigma_s \cdot p(\omega_i \to \omega_o) $$
         Where $\sigma_s$ is the scattering coefficient (part of $\sigma_t = \sigma_a + \sigma_s$) and $p$ is the phase function. The sources [S1, S2, unofficial] do not explicitly define $\sigma_s$ or $p$, but [S1, unofficial] mentions "direct lighting with attenuation". [S2, unofficial] calculates `Le` (emission/light contribution) and `transmittanceFromLight`.
       - Final Radiance:
         $$ L_o = L_{scatter} + L_{bg} \cdot T_{eye \to exit} $$
    
    *Note on [S2, unofficial] Loop:* The pseudocode in [S2, unofficial] suggests a loop where `Le` is calculated at each march point. However, the title "Single Scattering Event" and [S1, unofficial] description of "one single scattering event" suggest that the loop might be used to *find* the scattering point or that the implementation in [S2, unofficial] is a more general framework. Given the instruction to implement from the article, and the conflict, we follow the "Single Event" definition from [S1, unofficial] as the primary method, using the light calculation functions from [S2, unofficial]. The "Uniform Ray Marching" in the title likely refers to the deterministic finding of the scattering point via fixed steps or analytical calculation of $t_s$.

    **Revised Steps for Implementation:**
    1. Intersect ray with volume bounding box. Get $t_{entry}, t_{exit}$.
    2. If no intersection, return `getLightRadiance(Light, ray.origin + ray.direction * t_bg, ray.direction)`.
    3. Calculate scattering distance $t_s = \sigma_{max} / \sigma_t$.
    4. If $t_s > t_{exit} - t_{entry}$, return `getLightRadiance(Light, ray.origin + ray.direction * t_exit, ray.direction) * exp(-sigma_t * t_exit)`.
    5. Scattering point $\mathbf{x}_s = \mathbf{o} + (t_{entry} + t_s) \mathbf{d}$.
    6. Calculate transmittance from eye to $\mathbf{x}_s$: $T_{eye} = \exp(-\sigma_t \cdot (t_{entry} + t_s))$.
    7. Calculate light contribution at $\mathbf{x}_s$:
       - Determine direction to light $\mathbf{d}_l$.
       - Calculate transmittance from $\mathbf{x}_s$ to light: $T_{light} = \exp(-\sigma_t \cdot \text{dist}(\mathbf{x}_s, \text{light}))$.
       - Calculate incident radiance $L_{in}$ from light at $\mathbf{x}_s$ using `getLightRadiance` (Point or Sphere) [S2, unofficial].
    8. Compute scattered radiance. Assuming isotropic scattering or default phase function if not specified [G]:
       $$ L_{scatter} = L_{in} \cdot T_{light} \cdot \frac{\sigma_s}{\sigma_t} \cdot \frac{1}{4\pi} $$
       (Note: $\sigma_s/\sigma_t$ is the albedo. If $\sigma_a=0$, it is 1. Sources do not specify $\sigma_s$. We assume $\sigma_s = \sigma_t$ for pure scattering or leave as parameter [G]).
    9. Return $L_{scatter} \cdot T_{eye}$.

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def getPixelColor_VolumeSingleScatter_point(ray, volume, light, objects):
    # 1. Volume Intersection
    t_entry, t_exit = ray.intersect_aabb(volume.bounding_box)
    if t_entry is None:
        # Ray misses volume, intersect background
        t_bg, hit = ray.intersect_scene(objects)
        if t_bg is None:
            return Color(0, 0, 0)
        return getLightRadiance(light, ray.origin + ray.direction * t_bg, ray.direction)

    # 2. Scattering Point Calculation
    # Cumulative extinction exceeds sigma_max
    # t_s is distance from ray origin to scattering point
    # We need distance from entry point
    dist_to_scatter = volume.sigma_max / volume.sigma_t
    
    # Check if scattering happens within volume
    if dist_to_scatter > (t_exit - t_entry):
        # Ray exits volume without scattering
        t_exit_point = t_exit
        T_eye = exp(-volume.sigma_t * t_exit_point)
        L_bg = getLightRadiance(light, ray.origin + ray.direction * t_exit_point, ray.direction)
        return L_bg * T_eye

    # Scattering point coordinates
    t_s = t_entry + dist_to_scatter
    x_s = ray.origin + ray.direction * t_s
    
    # 3. Transmittance from Eye to Scattering Point
    T_eye = exp(-volume.sigma_t * t_s)
    
    # 4. Light Contribution at Scattering Point
    # Direction to light
    if light.type == POINT:
        L_dir = normalize(light.position - x_s)
        dist_to_light = length(light.position - x_s)
    elif light.type == SPHERE:
        # For sphere light, we might need to find the closest point on sphere surface
        # or treat it as an area light. Source [S2, unofficial] uses getPixelColorWithSphereLight
        # which handles the geometry internally.
        L_dir = normalize(light.position - x_s) # Approximation for direction
        dist_to_light = length(light.position - x_s)
    else:
        L_dir = ray.direction # Fallback
        
    # Transmittance from Scattering Point to Light
    T_light = exp(-volume.sigma_t * dist_to_light)
    
    # Incident Radiance from Light
    # Source [S2, unofficial] distinguishes between Point and Sphere light functions
    if light.type == POINT:
        L_in = getPixelColorPointLight(objects, -1, dist_to_light, ray, light) # Note: ray direction for light is L_dir
        # Correction: getPixelColorPointLight usually takes a ray. 
        # We construct a ray from x_s to light
        ray_to_light = Ray(x_s, L_dir)
        L_in = getPixelColorPointLight(objects, -1, dist_to_light, ray_to_light, light)
    else:
        ray_to_light = Ray(x_s, L_dir)
        L_in = getPixelColorWithSphereLight(objects, -1, dist_to_light, ray_to_light, light, 1, Importance_Solid_Angle)

    # 5. Scattering
    # Assuming isotropic phase function p = 1/(4*pi) and sigma_s = sigma_t (pure scattering)
    # If absorption exists, sigma_s < sigma_t. Source does not specify. [G]
    sigma_s = volume.sigma_t 
    phase = 1.0 / (4.0 * 3.14159265359)
    
    L_scatter = L_in * T_light * sigma_s * phase
    
    # 6. Final Radiance
    return L_scatter * T_eye

def getPixelColorPointLight(objects, id, t_max, ray, light):
    # Simplified point light model
    # Returns radiance from light attenuated by distance squared (inverse square law)
    # and potentially occlusion by objects
    dist = length(light.position - ray.origin)
    if dist > t_max:
        return Color(0,0,0)
    
    # Check occlusion
    occlusion_ray = Ray(ray.origin, normalize(light.position - ray.origin))
    t_hit, _ = occlusion_ray.intersect_scene(objects)
    if t_hit is not None and t_hit < dist:
        return Color(0,0,0)
        
    # Inverse square attenuation
    attenuation = 1.0 / (dist * dist)
    return light.color * attenuation

def getPixelColorWithSphereLight(objects, id, t_max, ray, light, flag, importance):
    # Simplified sphere light model
    # Returns radiance from sphere light
    dist = length(light.center - ray.origin)
    if dist > t_max:
        return Color(0,0,0)
        
    # Check occlusion
    occlusion_ray = Ray(ray.origin, normalize(light.center - ray.origin))
    t_hit, _ = occlusion_ray.intersect_scene(objects)
    if t_hit is not None and t_hit < dist:
        return Color(0,0,0)
        
    # Sphere light radiance calculation (simplified)
    # Source [S2, unofficial] uses a specific function. We approximate with inverse square and color
    attenuation = 1.0 / (dist * dist)
    return light.radiance * attenuation
```

**Parameters:**
- $\sigma_{max}$: Maximum extinction coefficient. Typical value: Not given in the sources. [S1, unofficial]
- $\sigma_t$: Extinction coefficient. Typical value: Not given in the sources. [S1, unofficial]
- Step size $\Delta s$: Used in [S3, unofficial] for numerical evaluation, but [S1, unofficial] uses analytical $t_s$. [G]

**Edge Cases and Pitfalls:**
- If $\sigma_t = 0$, division by zero occurs in $t_s$ calculation. Guard against this. [G]
- If the light is inside the volume, the transmittance calculation $T_{light}$ might be incorrect if the ray from $\mathbf{x}_s$ to light does not exit the volume. The source [S2, unofficial] calculates `transmittanceFromLight` using `getTransmittanceHomogeneos(x_march, lightHitPoint)`, implying a direct distance-based calculation. [S2, unofficial]
- Simple direct summation (if used instead of single event) produces systematic artifacts. Jitter the evaluation point to break these up [S3, unofficial].

## Subtopics

### Numerical Evaluation of Single Scatter
A variant where the integral is evaluated by marching along the path $\mathbf{x} - \hat{\mathbf{n}}s$ with a fixed step $\Delta s$ and summing the integrand values [S3, unofficial]. Pitfall: Simple direct summation produces systematic artifacts; jittering the evaluation point is recommended [S3, unofficial]. Comparison: Romberg or Gauss Quadrature integration are more accurate and may offer faster rendering or better quality [S3, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ per ray for the analytical single event method [S1, unofficial]. $O(N)$ for the numerical summation method where $N$ is the number of steps [S3, unofficial].
- **Memory Complexity:** $O(1)$ auxiliary memory.
- **Performance:** The single event simulation is fast as it avoids multiple samples per ray [S1, unofficial].
- **Strengths:** Simple to implement, fast, handles participating media without explicit geometry [S1, unofficial].
- **Limitations:** Only simulates single scattering, missing multiple scattering effects. Artifacts from fixed step size if numerical summation is used [S3, unofficial].

## Background
Originated from the need to render participating media without explicit surface geometry. The specific algorithm of simulating one single scattering event where the cumulative extinction exceeds $\sigma_{max}$ is described in Raab, Seibert and Keller (2008) [S1, unofficial]. The implementation details using point and sphere light functions are from a GitHub repository [S2, unofficial]. The numerical evaluation pitfalls are discussed in a report on volume rendering concepts [S3, unofficial].

## Sources
[S1] A Tile-Based Approach for Photo-Realistic Volume Rendering, http://hdl.handle.net/1794/23836, fetched 2026-10-26 (unofficial)
[S2] wangyuehi/VolumeSingleScattering, https://github.com/wangyuehi/VolumeSingleScattering, fetched 2026-10-26 (unofficial)
[S3] Concepts for Volume Rendering, https://jtessen.people.clemson.edu/reports/papers_files/volumerendering.pdf, fetched 2026-10-29 (unofficial)

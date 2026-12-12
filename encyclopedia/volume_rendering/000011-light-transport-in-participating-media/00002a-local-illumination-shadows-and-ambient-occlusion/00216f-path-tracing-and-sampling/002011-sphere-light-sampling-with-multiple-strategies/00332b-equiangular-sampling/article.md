# EquiAngular Sampling

Also called: Equiangular NEE, Equiangular distance sampling, Kulla and Fajardo sampling, Lighting Sampling, density sampling for point lights

## Overview
Equiangular sampling is a technique that importance samples the geometry term between a vertex and positions on a ray by sampling propagation distance proportional to the inverse squared length of the connecting edge [S1]. It minimizes variance when sampling direct lighting from point or small spherical lights in participating media, particularly when the light is partially occluded or when standard Next-Event Estimation (NEE) produces high noise due to the $1/r^2$ singularity [S2, unofficial][S4]. Unlike uniform solid angle or surface area sampling, it distributes samples uniformly in the angular domain subtended by the light, making it effective for single scattering scenarios [S3, unofficial][S6, unofficial].

## How it works
**Inputs:**
*   Ray origin $\mathbf{x}$ and direction $\vec{\omega}$ [S4].
*   Light position $\mathbf{K}$ (for point lights) or light segment endpoints [S1].
*   Integration bounds along the ray, typically defined by the near and far clipping planes or the extent of the participating medium [S4].

**Outputs:**
*   Sampled distance $t$ along the ray from the origin [S4].
*   Probability Density Function (PDF) value $p(t)$ for the sampled distance [S3, unofficial].

**Data Structures:**
*   Geometric parameters:
    *   $D$: The perpendicular distance from the light source to the ray line [S4].
    *   $\Delta$: The distance along the ray from the ray origin $\mathbf{x}$ to the orthogonal projection of the light onto the ray [S4].
    *   $\theta_a, \theta_b$: The angular bounds (in radians) subtended by the light source at the ray origin, or the bounds of the integration interval in the angular domain [S4][S6, unofficial].

**Steps:**

1.  **Compute Geometry:**
    Calculate the orthogonal projection of the light source onto the ray [S3, unofficial]. Let this projection point be $\mathbf{x}_p$ [G].
    Calculate $D = \|\mathbf{K} - \mathbf{x}_p\|$, the perpendicular distance from the light to the ray [S4].
    Calculate $\Delta$, the signed distance along the ray from the origin to the orthogonal projection of the light [S4].
    Determine the angular bounds $\theta_a$ and $\theta_b$ corresponding to the integration limits $a$ and $b$ along the ray [S4]. If the integration bounds are $t_{min}$ and $t_{max}$ relative to the projection, the angles are $\theta = \arctan((t - \Delta)/D)$ [S4]. Note that $a$ and $b$ (and thus $\theta_a, \theta_b$) can be negative if the projection lies outside the integration segment [S4].

2.  **Generate Random Number:**
    Generate a uniform random number $\xi \in [0, 1)$ [S3, unofficial][S4].

3.  **Sample Distance:**
    Calculate the sampled distance $t$ along the ray using the inverse CDF derived from the equiangular distribution:
    $$ t = D \tan\left((1 - \xi)\theta_a + \xi\theta_b\right) + \Delta $$
    The variable $t$ represents the integration variable along the ray after re-parameterization, where the origin is shifted to the orthogonal projection [S4].

4.  **Calculate PDF:**
    The PDF for the sampled distance $t$ is:
    $$ p(t) = \frac{D}{(\theta_b - \theta_a)(D^2 + t_{local}^2)} $$
    Where $t_{local} = t - \Delta$ is the distance from the orthogonal projection [S4].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def equiangular_sample(ray_origin, ray_direction, light_position, t_min, t_max):
    """
    Samples a point on the ray towards a point light using equiangular sampling.
    
    Args:
        ray_origin: 3D vector, origin of the ray.
        ray_direction: 3D vector, direction of the ray (normalized).
        light_position: 3D vector, position of the point light.
        t_min: float, minimum distance along the ray to consider.
        t_max: float, maximum distance along the ray to consider.
        
    Returns:
        t: float, sampled distance along the ray.
        pdf: float, probability density at the sampled distance.
    """
    # 1. Compute geometry
    # Vector from ray origin to light
    to_light = light_position - ray_origin
    
    # Project light onto ray line to find orthogonal projection
    # D_proj is the signed distance from ray_origin to the projection point
    D_proj = dot(to_light, ray_direction)
    
    # Perpendicular distance D from light to ray line
    # Vector from projection point to light
    proj_point = ray_origin + ray_direction * D_proj
    perp_vec = light_position - proj_point
    D = length(perp_vec)
    
    # Handle degenerate case where light is on the ray
    if D < 1e-6:
        # If light is on the ray, uniform sampling in distance might be safer or handled separately
        # For this implementation, we return a default or handle as error
        return (t_min + t_max) / 2.0, 1.0 / (t_max - t_min)

    # 2. Determine angular bounds
    # The integration bounds in distance are t_min and t_max.
    # We need the angles subtended by these bounds relative to the perpendicular projection.
    # Distance from projection to t_min bound
    dist_to_min = t_min - D_proj
    # Distance from projection to t_max bound
    dist_to_max = t_max - D_proj
    
    # Angles: theta = arctan(distance_along_ray / perpendicular_distance)
    theta_a = math.atan(dist_to_min / D)
    theta_b = math.atan(dist_to_max / D)
    
    # Ensure theta_a < theta_b
    if theta_a > theta_b:
        theta_a, theta_b = theta_b, theta_a
        
    # 3. Generate random number
    xi = random.random()
    
    # 4. Sample distance relative to projection
    # t_local = D * tan(lerp(theta_a, theta_b, xi))
    angle = (1.0 - xi) * theta_a + xi * theta_b
    t_local = D * math.tan(angle)
    
    # 5. Convert to world distance along ray
    t = t_local + D_proj
    
    # 6. Calculate PDF
    # pdf(t) = D / ((theta_b - theta_a) * (D^2 + t_local^2))
    pdf = D / ((theta_b - theta_a) * (D**2 + t_local**2))
    
    return t, pdf
```

**Parameters:**
*   $D$: Perpendicular distance from the light to the ray [S4].
*   $\theta_a, \theta_b$: Angular bounds [S4].
*   $t_{MAX}$: Maximum distance along the ray to consider for sampling [S2, unofficial].
*   $spr$ (samples per ray): Number of equi-angular samples used per ray. Typical value: around 4-5 yields better results than free-path sampling with comparable runtime [S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Singularity:** If the light is very close to the ray ($D \to 0$), the PDF becomes singular. A guard clause or alternative sampling strategy (e.g., uniform) is required for $D < \epsilon$ [G].
*   **Occlusion:** Equiangular sampling importance samples the geometry term, reducing noise near small spherical lights compared to standard NEE [S5]. Visibility tests (shadow rays) are still required to compute the final radiance [S3, unofficial].
*   **Multiple Lights:** For scenes with multiple lights, a for-loop is added outside the sampling procedure, similar to standard Next-Event Estimation (NEE), selecting one light per sample or using MIS [S3, unofficial].
*   **Area Lights:** The basic equiangular formula assumes a point light where $D$ is constant [S4]. For area lights, $D$ varies with the sampled point on the light surface [S4]. Using the light center as the projection point is an approximation that fails for large or stretched lights, leading to high variance at the edges [S1][S4].

## Subtopics

### [Area Light Sampling with Ray-Origin Centering](8975-area-light-sampling-with-ray-origin-centering.md)
Area Light Sampling with Ray-Origin Centering is a method for sampling rays toward area light sources of arbitrary shapes. It generalizes equi-angular sampling by using the sampled light point itself as the center for the sampling equations to distribute error uniformly over the light's surface. Unlike approximations that use an arbitrary point like the light center, this approach avoids the high variance and noisy edges that occur when the distance term $D^2$ in the probability density function (PDF) dominates for large or stretched lights. It builds on [EquiAngular Sampling](2272-equiangular-sampling.md) but adapts the distribution center dynamically per sample.

### Equiangular Sampling with NEE
Equiangular Sampling with NEE combines Next-Event Estimation (NEE) with equiangular sampling to handle both distant lights and small spherical lights inside clouds efficiently, avoiding noise from non-importance-sampled geometry terms [S8]. The method uses NEE for distant lights and equiangular sampling for small spherical lights inside the cloud, combining them via Multiple Importance Sampling (MIS) using exact path PDFs [S8]. This formulation allows equiangular sampling to be combined with null-scattering techniques, whereas previously it could only be combined with regular tracking-based or biased ray-marching-based transmittance sampling techniques [S8].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per light per sample, assuming geometric calculations are constant time [G]. For $N$ lights, it is $O(N)$ per shading point if all lights are tested, or $O(1)$ if a light selection strategy (like MIS) is used [G].
*   **Memory Complexity:** $O(1)$ auxiliary memory [G].
*   **Performance:** Renders single scattering scenes in less than 10 minutes with spp < 100 and spr = 4 on typical hardware [S3, unofficial]. It significantly reduces noise near small spherical lights compared to standard NEE [S5].
*   **Strengths:**
    *   Effectively handles the $1/r^2$ singularity of point lights [S4].
    *   Reduces noise near small spherical lights compared to standard NEE by importance sampling the geometry term [S5].
    *   Works well for single scattering [S3, unofficial].
*   **Limitations:**
    *   Primarily designed for single scattering; free-path sampling was rejected for multiple scattering due to noise and unbiasedness concerns [S3, unofficial].
    *   Cannot match the tail behavior of exponential sampling for deep penetration in homogeneous media [S6, unofficial].
    *   Approximations for area lights (using light center) fail for large lights [S1][S4].
*   **When to use:** Direct lighting from point or small spherical lights in participating media, especially when occlusion is present or the light is small relative to the scene [G].
*   **When not to use:** Multiple scattering (use free-path or other methods), large area lights (use specialized area light sampling), or when tail behavior is critical (combine with exponential sampling via MIS) [S6, unofficial].

## Background
Equiangular sampling was introduced by Kulla and Fajardo in 2012 [S5][S6, unofficial]. It was proposed as a method to importance sample the transmission term of a single point light in a homogeneous medium, avoiding the singularity near the light source by designing a PDF proportional to the $1/r^2$ term [S4]. The method makes equal angle steps along the ray, hence the name "equi-angular" [S4]. It has been used in various rendering systems, including those by Novák et al. [S6, unofficial]. The technique is a key component in modern path tracing implementations for participating media, often combined with null-scattering formulations to allow flexible integration with other sampling strategies [S8].

## Sources
[S1] Joint importance sampling of low-order volumetric scattering, https://doi.org/10.1145/2508363.2508411, fetched 2026-10-28
[S2] wangyuehi/VolumeSingleScattering, https://github.com/wangyuehi/VolumeSingleScattering, fetched 2026-10-26 (unofficial)
[S3] l0exy1h/VolumetricPathTracing-public, https://github.com/l0exy1h/VolumetricPathTracing-public, fetched 2026-10-26 (unofficial)
[S4] Importance sampling of area lights in participating media, https://doi.org/10.1145/2037826.2037899, fetched 2026-11-02
[S5] PDF A null-scattering path integral formulation of light transport, https://blogs.autodesk.com/media-and-entertainment/wp-content/uploads/sites/162/s2019_null_path_formulation_rev2.pdf, fetched 2026-10-29
[S6] Photon Beam Diffusion for Rendering, https://www.scribd.com/document/255860491/Photon-Beam-Diffusion, fetched 2026-10-29 (unofficial)
[S7] RealFusion 360° Reconstruction of Any Object from a Single Image, https://doi.org/10.1109/cvpr52729.2023.00816, fetched 2026-10-30
[S8] PDF A null-scattering path integral formulation of light transport, https://cs.dartmouth.edu/~wjarosz/publications/miller19null.pdf, fetched 2026-10-29

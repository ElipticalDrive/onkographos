# Direct Single Scattering via Precomputed Integral

Also called: Gamma function lookup, Ldss computation

## Overview
Computes the direct single scattering radiance $L_{dss}$ for a point $P$ on a surface by evaluating a precomputed 2D integral function $\Gamma$, accounting for absorption and out-scattering along both the illumination ray and the view ray [S1, unofficial]. It differs from its parent method, [Volume Single Scattering (Monte Carlo with Point Light)](2293-volume-single-scattering-monte-carlo-with-point-light.md), by replacing stochastic Monte Carlo integration with a deterministic, texture-based lookup of the analytical integral, thereby eliminating sampling noise and reducing computational cost at the expense of precomputation memory [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Camera position (origin $O$), surface point position ($P$), light position ($L$), surface normal ($N$), view direction ($V$), extinction coefficient ($k_t$), albedo, and material properties (Lambert/Phong) [S1, unofficial].
*   **Output:** Fragment color containing the direct single scattering radiance $L_{dss}$, attenuated by the view ray [S1, unofficial].

**Data Structures:**
*   `sampler1D monarctan`: 1D texture storing precomputed $\arctan$ values to avoid trigonometric instructions [S1, unofficial].
*   `sampler2D integrale`: 2D texture storing the precomputed Gamma function $\Gamma(\lambda, \gamma)$ [S1, unofficial].
*   `sampler1D gamma_lambert`: 1D texture for indirect Lambertian scattering integration [S1, unofficial].
*   `sampler2D gamma_phong`: 2D texture for indirect Phong scattering integration [S1, unofficial].
*   `uniform vec4 coeff_milieu`: Contains light intensity, albedo, and extinction coefficient ($k_t$) [S1, unofficial]. Layout: `rgb` = $I_0 \cdot \text{albedo} \cdot k_t^2 / 4\pi$, `a` = $k_t$ [S1, unofficial].
*   `uniform vec3 poslght`: Light position in camera space [S1, unofficial].
*   `uniform vec4 integralRange`: Scaling parameters for the Gamma function lookup [S1, unofficial]. Layout: `x` = minimum Gamma value, `y` = range Gamma value, `z` = minimum Gamma value, `w` = range Gamma value [S1, unofficial].

**Formulas:**
The direct single scattering integral is defined as [S1, unofficial]:
$$ \Gamma(\lambda, \gamma) = \int_0^\gamma \frac{\sin(\alpha)+1}{\pi} p(\alpha^+) e^{-k_t \lambda \cos(\alpha)} d\alpha $$
where $p(\alpha^+)$ is the phase function [S1, unofficial].

The implementation computes the radiance using the difference of two Gamma lookups scaled by $1/h$ and applies exponential view attenuation [S1, unofficial]:
$$ L_{dss} = \text{coeff\_milieu}.xyz \cdot e^{-k_t \cdot d} \cdot \frac{\Gamma(k_t h, \alpha_d) - \Gamma(k_t h, \alpha_0)}{h} $$
Note: The source publication lists a closed-form expression containing $e^{k_t h}$, but the provided shader implementation uses the Gamma difference divided by $h$ and applies $e^{-k_t d}$ for view attenuation [S1, unofficial].

**Parameters:**
*   $k_t$: Extinction coefficient (absorption + scattering) [S1, unofficial].
*   $h$: Distance from light to the closest point on the view ray perpendicular to the light direction [S1, unofficial].
*   $t$: Distance from light to the intersection point along the view ray (signed distance) [S1, unofficial].
*   $d$: Total distance from camera to point $P$ [S1, unofficial].

**Steps:**
1.  **Compute Ray Geometry:** Calculate view ray direction $\vec{rayDir} = \vec{posInScene}$, compute ray distance $d = \|\vec{rayDir}\|$, normalize $\vec{rayDir}$, compute $t = -\vec{poslght} \cdot \vec{rayDir}$, and compute $h = \|\vec{poslght} + \vec{rayDir} \cdot t\|$ [S1, unofficial].
2.  **Precompute Angles via Texture Lookup:** Map the ratios $-t/h$ and $(d-t)/h$ to texture coordinates using a scale factor of 20.0 to avoid direct `atan` instructions [S1, unofficial]. Compute $z = \frac{-t/h}{20.0} + 0.5$ and lookup $\alpha_0 = \text{texture1D}(\text{monarctan}, z).r$ [S1, unofficial]. Compute $w = \frac{(d-t)/h}{20.0} + 0.5$ and lookup $\alpha_d = \text{texture1D}(\text{monarctan}, w).r$ [S1, unofficial].
3.  **Lookup Gamma Function:** Compute $\lambda = k_t \cdot h$ [S1, unofficial]. Lookup $\Gamma(\lambda, \alpha_0)$ and $\Gamma(\lambda, \alpha_d)$ from the `integrale` texture [S1, unofficial].
4.  **Scale Gamma Values:** Apply linear scaling using `integralRange` to both Gamma results [S1, unofficial].
5.  **Compute Radiance:** Calculate the scattering term as $\frac{\Gamma(\lambda, \alpha_d) - \Gamma(\lambda, \alpha_0)}{h}$ [S1, unofficial]. Apply view attenuation by multiplying by $\text{coeff\_milieu}.xyz \cdot e^{-k_t \cdot d}$ [S1, unofficial].
6.  **Depth Test:** Ensure the fragment is the closest surface point by comparing fragment depth against a depth texture; discard fragments that fail the equality test [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_dss(pos_in_scene, poslght, coeff_milieu, integral_range, monarctan_tex, integrale_tex, depth_tex, frag_coord):
    """
    Computes Direct Single Scattering radiance using precomputed integrals.
    
    Args:
        pos_in_scene: tuple (x, y, z), position of the point in camera space.
        poslght: tuple (x, y, z), light position in camera space.
        coeff_milieu: tuple (r, g, b, a), [rgb: I0*albedo*kt^2/4pi, a: kt].
        integral_range: tuple (x, y, z, w), [x: min_gamma, y: range_gamma, z: min_gamma, w: range_gamma].
        monarctan_tex: 1D texture array for atan lookup.
        integrale_tex: 2D texture array for Gamma lookup.
        depth_tex: 2D texture array for depth comparison.
        frag_coord: tuple (x, y, z, w), fragment coordinates.
        
    Returns:
        tuple (r, g, b, a): Final color with DSS radiance.
    """
    # 1. Ray Geometry
    ray_dir = pos_in_scene
    ray_dist = math.sqrt(ray_dir[0]**2 + ray_dir[1]**2 + ray_dir[2]**2)
    if ray_dist < 1e-6:
        return (0.0, 0.0, 0.0, 0.0)
    ray_dir = (ray_dir[0]/ray_dist, ray_dir[1]/ray_dist, ray_dir[2]/ray_dist)
    
    # t: distance from light to intersection along ray (signed)
    t = -(poslght[0]*ray_dir[0] + poslght[1]*ray_dir[1] + poslght[2]*ray_dir[2])
    
    # h: perpendicular distance from light to ray
    closest_point = (poslght[0] + ray_dir[0]*t, poslght[1] + ray_dir[1]*t, poslght[2] + ray_dir[2]*t)
    h = math.sqrt(closest_point[0]**2 + closest_point[1]**2 + closest_point[2]**2)
    
    if h < 1e-6:
        return (0.0, 0.0, 0.0, 0.0)

    # 2. Angle Lookups (avoiding atan)
    # Scale factor 20.0 as per source
    coord_alpha0 = (t / (h * 20.0)) + 0.5
    coord_alpha_d = ((ray_dist - t) / (h * 20.0)) + 0.5
    
    # Clamp coordinates to texture bounds if necessary
    coord_alpha0 = max(0.0, min(1.0, coord_alpha0))
    coord_alpha_d = max(0.0, min(1.0, coord_alpha_d))
    
    alpha0 = monarctan_tex[coord_alpha0]
    alpha_d = monarctan_tex[coord_alpha_d]

    # 3. Gamma Lookup
    kt = coeff_milieu[3]
    lam = kt * h
    
    # Lookup Gamma(lam, alpha0) and Gamma(lam, alpha_d)
    gamma_0 = integrale_tex[(lam, alpha0)]
    gamma_d = integrale_tex[(lam, alpha_d)]
    
    # 4. Scale Gamma Values
    # Source: resultat.rg = resultat.rg * integralRange.zz + integralRange.xx
    gamma_0 = gamma_0 * integral_range[2] + integral_range[0]
    gamma_d = gamma_d * integral_range[2] + integral_range[0]
    
    # 5. Compute Radiance
    # Scattering term: (Gamma_d - Gamma_0) / h
    scattering_term = (gamma_d - gamma_0) / h
    
    # View attenuation: exp(-kt * d)
    view_attenuation = math.exp(-kt * ray_dist)
    
    # Final Color
    final_color = (coeff_milieu[0] * view_attenuation * scattering_term,
                   coeff_milieu[1] * view_attenuation * scattering_term,
                   coeff_milieu[2] * view_attenuation * scattering_term)
    
    # 6. Depth Test
    # Ensure this fragment is the closest surface
    depth_uv = (frag_coord[0] / 1024.0, frag_coord[1] / 1024.0)
    depth_val = depth_tex[depth_uv][0]
    
    # Equality test with epsilon
    if frag_coord[2] > depth_val + 0.0001:
        raise StopIteration("Discard fragment")
        
    return (final_color[0], final_color[1], final_color[2], 1.0)
```

## Subtopics

### [Shadow Volumes via Stencil Buffer and Shadow Planes](20435-shadow-volumes-via-stencil-buffer-and-shadow-planes.md)
Computes hard shadows on view rays for DSS by splitting the integration ray into lit and shadowed segments using shadow volumes generated from object silhouettes. It differs from sibling methods by explicitly handling occlusion along the view ray through hardware-accelerated stencil buffer operations on infinite shadow planes, rather than relying solely on depth maps or ray marching for shadow determination.

## Operating characteristics
*   **Time Complexity:** $O(1)$ per fragment for the DSS calculation, dominated by a constant number of texture lookups (2 for `monarctan`, 2 for `integrale`) and basic arithmetic [S1, unofficial]. This is significantly faster than Monte Carlo methods which require $N$ samples per pixel [S1, unofficial].
*   **Memory Complexity:** $O(1)$ additional memory for uniforms, plus the size of the precomputed textures (`monarctan`, `integrale`, etc.) [S1, unofficial]. The 2D Gamma texture size depends on the resolution of $k_t h$ and the angular range [S1, unofficial].
*   **Performance:** The method is optimized for real-time rendering by avoiding expensive trigonometric functions (`atan`, `sin`, `cos`) in favor of texture lookups [S1, unofficial].
*   **Strengths:** Noise-free results, deterministic, fast execution on GPU [S1, unofficial].
*   **Limitations:** Requires precomputation of the Gamma function texture, which depends on the phase function and extinction coefficient [S1, unofficial]. Limited to point lights (or directional lights approximated as point lights at infinity) [S1, unofficial]. Shadowing requires rendering shadow volumes in back-to-front order and using the stencil buffer to avoid drawing shadowed shadow planes, which adds implementation complexity [S1, unofficial].
*   **When to use:** Real-time rendering of participating media with point lights where noise-free single scattering is desired and precomputation is feasible [S1, unofficial].
*   **When not to use:** When the phase function changes dynamically, or when multiple scattering is significant [S1, unofficial].

## Background
The method originates from the work on "Real Time Single Scattering Effects" [S1, unofficial]. It leverages the analytical formulation of single scattering radiance for isotropic or Mie-hazy phase functions, reducing the integral to a 2D lookup table [S1, unofficial]. The approach was developed to optimize shader performance by replacing trigonometric computations with texture lookups and precomputed integrals [S1, unofficial].

## Sources
[S1] Real Time Single Scattering Effects, https://hal.science/hal-00622215v1, fetched 2026-10-26 (unofficial)

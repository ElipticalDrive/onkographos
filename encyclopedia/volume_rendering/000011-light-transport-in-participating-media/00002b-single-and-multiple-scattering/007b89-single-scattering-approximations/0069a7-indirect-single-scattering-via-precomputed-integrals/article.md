# Indirect Single Scattering via Precomputed Integrals

Also called: Ambient single scattering, Liss computation

## Overview
This method approximates the indirect single scattering contribution in participating media by precomputing angular integrals of the single-scattering term into lookup textures, allowing real-time evaluation via texture sampling [S1, unofficial]. It differs from direct single scattering methods by integrating the scattered light over the hemisphere of incoming directions weighted by surface reflectance, rather than computing scattering along a single view ray [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** Point position $P$, surface normal $\mathbf{n}$, light direction $\mathbf{L}$, view direction $\mathbf{V}$, distance to light $l = \|\mathbf{L}\|$, medium extinction coefficient $k_t$, surface diffuse reflectivity $k_d$, specular reflectivity $k_s$, shininess exponent $n$ [S1, unofficial].
- **Outputs:** Indirect single scattering radiance $L_{iss}(P)$ added to the pixel color [S1, unofficial].

**Data Structures:**
- `gamma_lambert`: 1D array storing $\Gamma_L(\lambda)$ values [S1, unofficial].
- `gamma_phong`: 2D array storing $\Gamma_P(\phi', \lambda)$ values [S1, unofficial].
- `integral_range`: Vector $(x, y, z, w)$ defining the affine mapping for texture lookups: $value = texture.r \cdot y + x$ for Lambertian, and $texture.r \cdot w + z$ for Phong [S1, unofficial].

**Formulas:**
The indirect single scattering radiance is computed separately for Lambertian and Phong components [S1, unofficial].

For Lambertian surfaces:
$$ L_{iss}(P) = \frac{k_t^2 \Omega_{IS}}{4\pi} \frac{2\pi k_d \cos(\phi_n)}{k_t l} \Gamma_L(k_t l) $$
where $\Gamma_L(\lambda)$ is:
$$ \Gamma_L(\lambda) = \int_0^{\pi/2} \int_{\phi-\pi/2}^{\pi/2} \frac{\cos(\alpha-\phi)+1}{\pi} p(\alpha_+) e^{-\lambda \cos(\alpha)} \cos(\phi) \, d\alpha \, d\phi $$
Here, $\phi_n$ is the angle of the normal vector in a spherical coordinate system centered on $P$, and $\Omega_{IS}$ is the solid angle of the light source [S1, unofficial].

For Phong surfaces (if specular component exists):
$$ L_{iss}(P) = \frac{k_t^2 \Omega_{IS}}{4\pi} \frac{k_s}{k_t l} \Gamma_P(\phi', k_t l) $$
where $\Gamma_P(\phi', \lambda)$ is:
$$ \Gamma_P(\phi', \lambda) = \int_0^{\pi/2} \int_0^{\pi} \int_{\phi'-\pi/2}^{\pi/2} \frac{\cos(\alpha-\phi')+1}{\pi} p(\alpha_+) e^{-\lambda \cos(\alpha)} \cos^n(\phi) \, d\alpha \, d\phi \, d\theta $$
$\phi'$ is the angle between the light direction and the view direction [S1, unofficial].

**Steps:**
1. Compute distance to light: $l = \|\mathbf{L}\|$ [S1, unofficial].
2. Compute Lambertian term:
   - Scale distance by extinction: $\lambda = k_t l$ [S1, unofficial].
   - Lookup $\Gamma_L(\lambda)$ from `gamma_lambert` using $\lambda/10.0$ as the texture coordinate and apply `integral_range` to get the value [S1, unofficial].
   - Compute $L_{iss, Lambert} = \frac{2\pi \cos(\phi_n) \Gamma_L}{k_t l}$ [S1, unofficial].
   - Multiply by material diffuse color $k_d$ [S1, unofficial].
3. Compute Phong term (if $k_s > 0$):
   - Compute the specular term `dre = max(dot(reflect(-L, N), -V), 0.0)` to use as the second texture coordinate for the Phong lookup, as implemented in the source [S1, unofficial].
   - Lookup $\Gamma_P$ from `gamma_phong` using $(\lambda/10.0, \text{dre})$ as coordinates and apply `integral_range` [S1, unofficial].
   - Compute $L_{iss, Phong} = \frac{\Gamma_P}{k_t l}$ [S1, unofficial].
   - Multiply by material specular color $k_s$ [S1, unofficial].
4. Combine with direct illumination and apply attenuation:
   - $Color_{final} = Color_{direct} + k_t \cdot (L_{iss, Lambert} + L_{iss, Phong}) \cdot e^{-k_t \cdot dist} \cdot Attenuation$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def reflect(I, N):
    return [I[i] - 2 * dot(I, N) * N[i] for i in range(3)]

def texture1D(tex, u):
    idx = int(u * (len(tex) - 1))
    return tex[max(0, min(idx, len(tex) - 1))]

def texture2D(tex, u, v):
    u_idx = int(u * (len(tex[0]) - 1))
    v_idx = int(v * (len(tex) - 1))
    return tex[max(0, min(v_idx, len(tex) - 1))][max(0, min(u_idx, len(tex[0]) - 1))]

def compute_iss(light_dir, normal, view_dir, light_dist, dist_to_camera, kt, kd, ks, n, integral_range, gamma_lambert, gamma_phong, direct_color, att):
    l = light_dist
    lam = kt * l
    lambert_term = dot(normal, light_dir)
    iss_lambert = [0.0, 0.0, 0.0]
    if lambert_term > 0.0:
        gamma_l = texture1D(gamma_lambert, lam / 10.0)
        gamma_l = gamma_l * integral_range[1] + integral_range[0]
        iss_lambert_val = (2.0 * math.pi * lambert_term * gamma_l) / lam
        iss_lambert = [kd * iss_lambert_val, kd * iss_lambert_val, kd * iss_lambert_val]
    iss_phong = [0.0, 0.0, 0.0]
    if ks > 0.0:
        R = reflect([-x for x in light_dir], normal)
        E = [-x for x in view_dir]
        dre = max(dot(R, E), 0.0)
        gamma_p = texture2D(gamma_phong, lam / 10.0, dre)
        gamma_p = gamma_p * integral_range[3] + integral_range[2]
        iss_phong_val = gamma_p / lam
        iss_phong = [ks * iss_phong_val, ks * iss_phong_val, ks * iss_phong_val]
    iss_total = [iss_lambert[i] + iss_phong[i] for i in range(3)]
    final_color = [direct_color[i] + kt * iss_total[i] * math.exp(-kt * dist_to_camera) * att for i in range(3)]
    return final_color
```

**Parameters:**
- $l$: Distance from point $P$ to the light source [S1, unofficial].
- $k_d$: Diffuse reflectivity (albedo) [S1, unofficial].
- $k_s$: Specular reflectivity [S1, unofficial].
- $n$: Shininess exponent [S1, unofficial].
- $\phi_n$: Angle of the normal vector in the spherical coordinate system centered on $P$ [S1, unofficial].

**Edge Cases and Pitfalls:**
- The method assumes the distance to scattering points $d_{\phi,\theta} = \infty$ to avoid complexity, which is a coarse approximation [S1, unofficial].
- The number of instructions in the shader can exceed GPU capacity if direct and indirect computations are combined in a single pass [S1, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ per pixel for the lookup and arithmetic operations, assuming texture lookups are constant time [S1, unofficial].
- **Memory Complexity:** Depends on the resolution of `gamma_lambert` and `gamma_phong` textures [S1, unofficial].
- **Strengths:** Real-time performance due to precomputed integrals and texture lookups [S1, unofficial].
- **Limitations:** Approximation error due to the infinite distance assumption for scattering points [S1, unofficial]. Limited to single scattering [S1, unofficial].

## Background
This method was introduced in "Real Time Single Scattering Effects" [S1, unofficial]. It builds on the analytical formulation of single scattering in participating media and uses precomputed integrals to accelerate the evaluation of indirect single scattering [S1, unofficial].

## Sources
[S1] Real Time Single Scattering Effects, https://hal.science/hal-00622215v1, fetched 2026-10-26 (unofficial)

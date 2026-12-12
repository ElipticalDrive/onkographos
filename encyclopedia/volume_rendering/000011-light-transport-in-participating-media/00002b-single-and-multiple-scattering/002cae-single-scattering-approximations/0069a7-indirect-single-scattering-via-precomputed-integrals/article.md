# Indirect Single Scattering via Precomputed Integrals

Also called: Ambient single scattering, Liss computation

## Overview
This method approximates the indirect single scattering contribution in participating media by precomputing angular integrals of the single-scattering term into lookup textures, allowing real-time evaluation via texture sampling [S1, unofficial]. It differs from direct single scattering methods by integrating the scattered light over the hemisphere of incoming directions weighted by surface reflectance, rather than computing scattering along a single view ray [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** Point position $P$, surface normal $\mathbf{n}$, light direction $\mathbf{L}$, view direction $\mathbf{V}$, distance to light $l = \|\mathbf{L}\|$, medium extinction coefficient $k_t$, surface diffuse reflectivity $k_d$, specular reflectivity $k_s$, shininess exponent $n$ [S1, unofficial].
- **Outputs:** Indirect single scattering radiance $L_{iss}(P)$ added to the pixel color [S1, unofficial].

**Data Structures:**
- `gamma_lambert`: 1D texture storing $\Gamma_L(\lambda)$ values [S1, unofficial].
- `gamma_phong`: 2D texture storing $\Gamma_P(\phi', \lambda)$ values [S1, unofficial].
- `integralRange`: Uniform vector $(x, y, z, w)$ defining the affine mapping for texture lookups: $value = texture.r \cdot range.y + range.x$ for Lambertian, and $texture.r \cdot range.w + range.z$ for Phong [S1, unofficial].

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
   - Lookup $\Gamma_L(\lambda)$ from `gamma_lambert` using $\lambda$ (scaled by 10.0 in the source implementation) and `integralRange` to get the value [S1, unofficial].
   - Compute $L_{iss, Lambert} = \frac{6.2831853 \cdot k_d \cos(\phi_n) \cdot \Gamma_L}{k_t l}$ [S1, unofficial].
   - Multiply by material diffuse color [S1, unofficial].
3. Compute Phong term (if $k_s > 0$):
   - Compute $\phi'$ from $\mathbf{L}$ and $\mathbf{V}$ [S1, unofficial].
   - Lookup $\Gamma_P(\phi', \lambda)$ from `gamma_phong` using $\lambda$ and $\phi'$ and `integralRange` [S1, unofficial].
   - Compute $L_{iss, Phong} = \frac{k_s \cdot \Gamma_P}{k_t l}$ [S1, unofficial].
   - Multiply by material specular color [S1, unofficial].
4. Combine with direct illumination and apply attenuation:
   - $Color_{final} = Color_{direct} + k_t \cdot (L_{iss, Lambert} + L_{iss, Phong}) \cdot e^{-k_t \cdot dist} \cdot Attenuation$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_iss(light_dir, normal, view_dir, light_dist, dist_to_camera, kt, kd, ks, n, integral_range, gamma_lambert_tex, gamma_phong_tex, direct_color, att):
    # light_dir: normalized vector from point to light
    # normal: surface normal
    # view_dir: normalized vector from point to camera
    # light_dist: distance from point to light source
    # dist_to_camera: distance from point to camera
    # kt: extinction coefficient
    # kd: diffuse reflectivity
    # ks: specular reflectivity
    # n: shininess exponent
    # integral_range: (x, y, z, w) for affine texture mapping
    # gamma_lambert_tex: 1D array of floats
    # gamma_phong_tex: 2D array of floats
    # direct_color: direct illumination color
    # att: attenuation factor

    l = light_dist
    factors_r = l * kt  # lambda = kt * l

    # Lambertian term
    lambert_term = dot(normal, light_dir)
    iss_lambert_rgb = vec3(0.0)
    if lambert_term > 0.0:
        # Lookup Gamma_L: source uses factors.r / 10.0 as texture coordinate
        tex_coord_l = factors_r / 10.0
        gamma_l = texture1D(gamma_lambert_tex, tex_coord_l).r
        # Apply integral range affine mapping
        gamma_l = gamma_l * integral_range.y + integral_range.x

        # Liss_L = (kt^2 * Omega_IS / 4pi) * (2pi * kd * cos(phi_n) / (kt * l)) * Gamma_L
        # Source simplifies constants: 6.2831853 approx 2*pi
        iss_lambert_val = (2.0 * 3.14159265 * lambert_term * gamma_l) / factors_r
        iss_lambert_rgb = kd * iss_lambert_val

    # Phong term
    iss_phong_rgb = vec3(0.0)
    if ks > 0.0:
        # Compute dre = max(dot(R, E), 0.0) as proxy for phi' in precomputed texture
        R = reflect(-light_dir, normal)
        E = -view_dir  # eyeVec in source is camera-to-point
        dre = max(dot(R, E), 0.0)

        # Lookup Gamma_P: source uses (lambda/10.0, dre)
        tex_coord_p = vec2(factors_r / 10.0, dre)
        gamma_p = texture2D(gamma_phong_tex, tex_coord_p).r
        # Apply integral range affine mapping
        gamma_p = gamma_p * integral_range.w + integral_range.z

        # Liss_P = (kt^2 * Omega_IS / 4pi) * (ks / (kt * l)) * Gamma_P
        iss_phong_val = gamma_p / factors_r
        iss_phong_rgb = ks * iss_phong_val

    # Combine ISS with direct illumination and apply attenuation
    iss_total = iss_lambert_rgb + iss_phong_rgb
    final_color = direct_color + kt * iss_total * exp(-kt * dist_to_camera) * att
    return final_color

def texture1D(tex, u):
    # Standard 1D texture lookup with clamping
    idx = int(u * (len(tex) - 1))
    return vec4(tex[max(0, min(idx, len(tex) - 1))], 0.0, 0.0, 0.0)

def texture2D(tex, uv):
    # Standard 2D texture lookup with clamping
    u, v = uv
    u_idx = int(u * (tex.shape[1] - 1))
    v_idx = int(v * (tex.shape[0] - 1))
    return vec4(tex[max(0, min(v_idx, tex.shape[0]-1))][max(0, min(u_idx, tex.shape[1]-1))], 0.0, 0.0, 0.0)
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

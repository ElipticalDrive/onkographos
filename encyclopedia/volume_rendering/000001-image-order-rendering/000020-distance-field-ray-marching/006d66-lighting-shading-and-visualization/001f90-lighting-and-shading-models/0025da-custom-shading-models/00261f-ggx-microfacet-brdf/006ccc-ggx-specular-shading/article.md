# GGX Specular Shading
## Overview
GGX Specular Shading is a path-tracing shading method for voxel-based volume rendering that combines a Cook-Torrance microfacet model with GGX specular reflection, Lambertian diffuse shading from an irradiance cache, and dielectric transmission handling [S1, unofficial]. It differs from its parent [GGX Microfacet BRDF](3715-ggx-microfacet-brdf.md) by providing the complete shading loop (emission, reflection, refraction, and diffuse accumulation) rather than just the BRDF components [S1, unofficial]. It is distinct from [Specular Reflection](5690-specular-reflection.md) by including transmission and diffuse GI, and from [Microfacet BRDF with Simplified GGX and Schlick Fresnel](10259-microfacet-brdf-with-simplified-ggx-and-schlick-fresnel.md) by using the full Cook-Torrance formulation with explicit transmission logic [S1, unofficial].

## How it works
**Inputs:**
- `rayDir`: Current ray direction (normalized) [S1, unofficial].
- `normal`: Surface normal at hit point (normalized) [S1, unofficial].
- `material`: Material properties including `albedo` (RGB tuple), `metallic` (float), `roughness` (float), `transmission` (float), `ior` (float), `emission_color` (RGB tuple), `emission_strength` (float) [S1, unofficial].
- `u_gi`: Irradiance cache texture for diffuse GI [S1, unofficial].
- `u_gi_scale`: Scale factor for GI contribution [S1, unofficial].
- `rng`: Random number generator state [S1, unofficial].
- `u_max_bounces`: Maximum path depth [S1, unofficial].

**Outputs:**
- `radiance`: Accumulated radiance value [S1, unofficial].

**Data Structures:**
- `Material`: Defined in [S1, unofficial]. Fields: `id`, `name`, `use_voxel_color`, `albedo` (tuple), `metallic`, `roughness`, `emission_color`, `emission_strength`, `emission_use_voxel_color`, `transmission`, `ior`, `flags`, `extra` [S1, unofficial].
- `VoxelGrid`: Defined in [S1, unofficial]. Fields: `rgba` (4D array), `material_id` (3D array), `dims` [S1, unofficial].

**Steps:**
1. Initialize `radiance = 0`, `throughput = 1` [S1, unofficial].
2. Loop `bounce` from 0 to `u_max_bounces`:
   a. Add `throughput * material.emission_color * material.emission_strength` to `radiance` [S1, unofficial].
   b. If `material.transmission > 0.0`:
      i. Compute `ndv_trans = abs(dot(normal, rayDir))` [S1, unofficial].
      ii. Compute Fresnel reflectance `F = fresnel_dielectric(ndv_trans, material.ior)` [S1, unofficial].
      iii. If `random01(rng) < F`, set `rayDir` to reflected direction and continue [S1, unofficial].
      iv. Else, call `transmit_block`. If it returns `false`, add `throughput * sample_env(rayDir)` to `radiance` and break [S1, unofficial].
   c. If `landed` is true:
      i. Update hit point, cell, normal, and material [S1, unofficial].
      ii. If opaque (or after reflection):
          1. Compute `view = -rayDir` [S1, unofficial].
          2. Compute `ndv = max(dot(normal, view), 1e-4)` [S1, unofficial].
          3. Compute `fresnelF0 = mix(vec3(0.04), material.albedo[:3], material.metallic)` [S1, unofficial].
          4. Compute `viewFresnel` using Schlick approximation [G].
          5. Compute `diffuse = (1.0 - viewFresnel) * (1.0 - material.metallic) * material.albedo[:3]` [S1, unofficial].
          6. Add diffuse radiance: `throughput * diffuse * texelFetch(u_gi, uv_coords).rgb * u_gi_scale` [S1, unofficial].
          7. Sample GGX microfacet normal: `microNormal = ggx_sample(normal, material.roughness, rng)` [S1, unofficial].
          8. Compute reflected direction using `microNormal` and `view` [G].
          9. Update `throughput` by multiplying with BRDF value and geometry term [G].
          10. Update `rayDir` to reflected direction [G].
   d. If `landed` is false, break loop [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ggx_specular_shading(ray_dir, normal, material, u_gi, u_gi_scale, rng, u_max_bounces):
    radiance = 0.0
    throughput = 1.0
    ray_dir = normalize(ray_dir)
    normal = normalize(normal)

    for bounce in range(u_max_bounces):
        radiance += throughput * material.emission_color * material.emission_strength

        if material.transmission > 0.0:
            ndv_trans = abs(dot(normal, ray_dir))
            fresnel = fresnel_dielectric(ndv_trans, material.ior)
            if random01(rng) < fresnel:
                ray_dir = reflect(ray_dir, normal)
                continue
            else:
                # Sources do not specify transmit_block implementation [G]
                if not transmit_block(ray_dir, normal, material.ior, rng):
                    radiance += throughput * sample_env(ray_dir)
                    break

        view = -ray_dir
        ndv = max(dot(normal, view), 1e-4)

        fresnelF0 = mix(vec3(0.04), material.albedo[:3], material.metallic)
        viewFresnel = fresnelF0 + (1.0 - fresnelF0) * (1.0 - ndv)**5

        diffuse = (1.0 - viewFresnel) * (1.0 - material.metallic) * material.albedo[:3]
        # Sources do not specify UV coordinates for texelFetch [G]
        gi_color = u_gi.sample(uv_coords).rgb
        radiance += throughput * diffuse * gi_color * u_gi_scale

        micro_normal = ggx_sample(normal, material.roughness, rng)
        ray_dir = reflect(ray_dir, micro_normal)

        D = ggx_distribution(micro_normal, normal, material.roughness)
        G = schlick_ggx(micro_normal, normal, view, material.roughness)
        F = fresnel_schlick(ndv, fresnelF0)
        throughput *= (D * G * F) / (4.0 * max(dot(view, micro_normal), 1e-4))

def random01(rng): return rng.uniform(0.0, 1.0)
def fresnel_dielectric(cos_theta, ior):
    f0 = ((1.0 - ior) / (1.0 + ior))**2
    return f0 + (1.0 - f0) * (1.0 - cos_theta)**5
def sample_irradiance_cache(u_gi, uv): return u_gi.sample(uv)
def sample_env(ray_dir): return vec3(0.0) # Placeholder for environment map [G]
def ggx_sample(normal, roughness, rng):
    alpha = roughness**2
    cos_theta = sqrt((1.0 - rng.uniform(0.0, 1.0)) / (1.0 + (alpha**2 - 1.0) * rng.uniform(0.0, 1.0)))
    sin_theta = sqrt(1.0 - cos_theta**2)
    phi = 2.0 * 3.14159265358979 * rng.uniform(0.0, 1.0)
    return local_to_world(normal, sin_theta * cos(phi), sin_theta * sin(phi), cos_theta)
def ggx_distribution(h, n, roughness):
    alpha = roughness**2
    cos_theta = max(dot(h, n), 0.0)
    denom = (1.0 - cos_theta**2) * (1.0 - alpha**2) + cos_theta**2
    return alpha**2 / (3.14159265358979 * denom**2)
def schlick_ggx(h, n, v, roughness):
    cos_theta_v = max(dot(v, h), 0.0)
    cos_theta_h = max(dot(h, n), 0.0)
    k = (roughness + 1.0)**2 / 8.0
    return 1.0 / ((1.0 + k * (1.0 - cos_theta_v)) * (1.0 + k * (1.0 - cos_theta_h)))
def fresnel_schlick(cos_theta, f0): return f0 + (1.0 - f0) * (1.0 - cos_theta)**5
def local_to_world(n, x, y, z):
    # Construct orthonormal basis from surface normal [G]
    sign = 1.0 if n.z < 0.0 else -1.0
    a = -1.0 / (sign + n.z)
    b = n.x * n.y * a
    v1 = vec3(1.0 + sign * n.x * n.x * a, sign * n.x * n.y * a, -n.x)
    v2 = vec3(b, sign + n.y * n.y * a, -n.y)
    return v1 * x + v2 * y + n * z
```

**Parameters:**
- `u_max_bounces`: Maximum number of bounces. Typical value: Not given in the sources.
- `u_gi_scale`: Scale for GI contribution. Typical value: Not given in the sources.
- `roughness`: GGX roughness parameter. Typical value: 0.5 (from Material default) [S1, unofficial].
- `ior`: Index of refraction. Typical value: 1.45 (from Material default) [S1, unofficial].

**Edge cases and pitfalls:**
- Precision: Use `1e-4` for `ndv` to avoid division by zero [S1, unofficial].
- Boundaries: Handle transmission failures gracefully by sampling environment [S1, unofficial].
- Degenerate input: Ensure `normal` and `ray_dir` are normalized [G].

## Subtopics

### Cook-Torrance Refraction with Jacobian
A modification of the Cook-Torrance model for surface-to-surface refraction by recalculating the Jacobian matrix for the transform between half-vector and outgoing vector [S2, unofficial]. The refraction BSDF is given by $f_r = \frac{D \cdot G \cdot F}{4 \cdot |n \cdot o| \cdot |n \cdot i| \cdot |J|}$, where $D$ is the microfacet distribution function (Beckmann), $G$ is the shadowing term (numerical approximation to Smith shadowing function), $F$ is Fresnel, and $J$ is the Jacobian determinant [S2, unofficial]. The half-vector in refraction indicates the normal of the sampled microfacet, obtained by $h = \text{normalize}(v + l)$ if BSDF needs to be determined from arbitrary incoming and outgoing radiance [S2, unofficial]. For anisotropic materials, the roughness coefficient inside the shadowing term $G$ is substituted by $1/\sqrt{\text{roughness}_x \cdot \text{roughness}_y}$ [S2, unofficial].

## Operating characteristics
- Time complexity: Not given in the sources.
- Memory complexity: Not given in the sources.
- Measured performance: Not given in the sources.
- Scaling: Not given in the sources.
- Strengths: Not given in the sources.
- Limitations: Not given in the sources.
- When to use: Not given in the sources.
- When not: Not given in the sources.

## Background
Originated from the Cook-Torrance microfacet model and GGX distribution, adapted for voxel-based volume rendering [S1, unofficial]. The refraction variant with Jacobian calculation is based on Walter et al. (2007) [S2, unofficial]. Used in voxel-based rendering systems like Voxmat [S1, unofficial].

## Sources
[S1] HollaFoil/Voxmat, https://github.com/HollaFoil/Voxmat, fetched 2026-10-28 (unofficial)
[S2] [GAPT Series - 10] Rendering Effects - Daqi's Blog, https://dqlin.xyz/tech/2017/06/30/10_fx/, fetched 2026-10-29 (unofficial)

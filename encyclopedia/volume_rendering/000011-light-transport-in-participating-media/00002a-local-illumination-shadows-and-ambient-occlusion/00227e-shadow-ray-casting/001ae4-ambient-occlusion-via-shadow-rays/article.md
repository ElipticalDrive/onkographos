# Ambient Occlusion via Shadow Rays

Also called: Ray-traced AO, Shadow Ray Ambient Occlusion

## Overview
Ambient Occlusion via Shadow Rays approximates the lack of secondary (reflected) light by casting shadow rays into the hemisphere above a surface point to determine geometric obscurance [S1, unofficial]. It measures the part of the hemisphere obscured by neighboring surfaces, expressing the lack of secondary light rays coming to specific parts of the scene [S1, unofficial]. The method is a property of geometry independent of lighting conditions and viewpoint, allowing it to be combined with arbitrary direct illumination [S1, unofficial]. Unlike screen-space approximations or precomputed cache methods, this technique uses explicit ray tracing to evaluate visibility, providing higher accuracy at the cost of higher computational complexity [S3, unofficial].

## How it works
**Inputs:** Surface point $\mathbf{p}$, surface normal $\mathbf{n}$, volume texture or scene geometry, sampling parameters (number of rays, samples per ray, density thresholds) [S4, unofficial][S6, unofficial].
**Outputs:** Ambient occlusion factor $AO \in [0, 1]$ or radiance contribution $L_r$ [S2, unofficial][S4, unofficial].

**Data Structures:**
*   **Ray:** Origin $\mathbf{o}$, direction $\mathbf{d}$ (normalized) [G].
*   **Volume Texture:** 3D texture storing density values in the red channel [S4, unofficial].
*   **Accessor:** `texture(volumeTexture, pos)[0]` returns the sampled density value [S4, unofficial].
*   **Sphere Sampler:** Function `sample_uniform_sphere(i)` returns a deterministic direction on the unit sphere [S4, unofficial].
*   **Hemisphere Sampler:** Function `cosine_sample_hemisphere(u)` returns a direction in the hemisphere oriented by $\mathbf{n}$ using blue noise [S6, unofficial].

**Formulas:**
The fundamental ambient occlusion integral is defined as [S1, unofficial]:
$$ A(p) = \frac{1}{\pi} \int_{\Omega} V(p, \omega) \cos \theta \, d\omega $$
where $V(p, \omega)$ is the visibility function (1 if visible, 0 if occluded), $\Omega$ is the hemisphere oriented by the normal, and $\theta$ is the angle between $\mathbf{n}$ and $\omega$ [S1, unofficial].

A simplified density-weighted approximation used in volume rendering [S4, unofficial] is:
$$ AO = \text{clamp}\left(2 \cdot \exp\left(\frac{-7.0}{N_R N_S} \sum_{i=0}^{N_R-1} \sum_{j=0}^{N_S-1} I \cdot \mathbb{I}(I \in [T_{min}, T_{max}])\right), 0, 1\right) $$
where $I$ is the sampled density at each step, $N_R$ is the number of rays, $N_S$ is the number of samples per ray, and $T_{min}, T_{max}$ are density thresholds [S4, unofficial].

**Steps:**
1.  **Normal Estimation:** If not provided, compute the gradient $\mathbf{g}$ at $\mathbf{p}$ using central differences [S4, unofficial]. Set $\mathbf{n} = -\text{normalize}(\mathbf{g})$ [S4, unofficial]. If $\|\mathbf{g}\|$ is negligible, use a default normal (e.g., $(0,0,1)$) [S4, unofficial].
2.  **Tangent Basis:** Construct a local tangent space [S6, unofficial]. Choose $\mathbf{t}_0$ orthogonal to $\mathbf{n}$ (if $|n_z| > 0.5$, $\mathbf{t}_0 = (1,0,0)$, else $\mathbf{t}_0 = (0,1,0)$), orthogonalize $\mathbf{t}_0$ against $\mathbf{n}$, normalize it, and compute $\mathbf{t}_1 = \mathbf{n} \times \mathbf{t}_0$ [S6, unofficial].
3.  **Sampling:**
    *   *Uniform Sphere Method:* Loop $i$ from $0$ to $9$ (10 rays total) [S4, unofficial]. Get direction $\mathbf{d}_i = \text{sample\_uniform\_sphere}(i)$ [S4, unofficial].
    *   *Cosine-Weighted Hemisphere Method:* Loop 2 times [S6, unofficial]. Sample direction $\mathbf{d}_{local}$ in tangent space using blue noise [S6, unofficial]. Transform to world space: $\mathbf{d} = \mathbf{t}_0 d_{local.x} + \mathbf{t}_1 d_{local.y} + \mathbf{n} d_{local.z}$ [S6, unofficial].
4.  **Ray Casting & Accumulation:**
    *   Initialize `occlusion = 0.0` or `L_r = 0.0` [S4, unofficial][S2, unofficial].
    *   For each ray direction $\mathbf{d}$:
        *   Offset origin: $\mathbf{o} = \mathbf{p} + \mathbf{d} \cdot 0.01$ [S4, unofficial].
        *   Loop $j$ from $0$ to $N_S-1$:
            *   Increment position: $\mathbf{p}_{sample} = \mathbf{o} + \mathbf{d} \cdot (j+1) \cdot 0.01$ (or incremental $\mathbf{p}_{sample} += \mathbf{d} \cdot 0.01$) [S4, unofficial].
            *   Check bounds: If $\mathbf{p}_{sample}$ is outside the volume bounds, break [S4, unofficial].
            *   Sample density: $I = \text{texture}(\text{volumeTexture}, \mathbf{p}_{sample}).r$ [S4, unofficial].
            *   *Visibility Check:* Binary visibility checks for geometry intersection [S1, unofficial]. Density-weighted models check thresholds [S4, unofficial].
            *   *Accumulate:*
                *   If using density-weighted exponential model [S4, unofficial]: If $T_{min} < I < T_{max}$, `occlusion += -7.0 * I / (N_R * N_S)`.
                *   If using standard hemisphere integration [S2, unofficial]: If not in shadow, `L_r += (1 - inShadow) * \cos \theta * 2 / \pi` (Uniform) or `L_r += (1 - inShadow) / \pi` (Cosine-weighted, with $\rho=1$).
5.  **Finalize:**
    *   *Density Model:* Return $\text{clamp}(2 \cdot \exp(\text{occlusion}), 0.0, 1.0)$ [S4, unofficial].
    *   *Hemisphere Model:* Average $L_r$ over $N_R$ samples [S2, unofficial]. Multiply object color by $L_r$ [S2, unofficial].
    *   *Advanced Lighting Model:* Apply falloff [S6, unofficial]. Let $t = (\text{hitDist} / 24.0)^{\text{ambientExponent}}$ [S6, unofficial]. Compute `incoming = dir.y * 0.2 + 0.8` [S6, unofficial]. Add `ambientColor * (incoming * t)` and `constantColor * (incoming * max(1.0, hitDist * 0.25))` to output, then divide by 2.0 [S6, unofficial].

**Pseudocode (Density-Weighted Volume AO):**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_ambient_occlusion_density(pos, volume_texture, num_rays=10, num_samples=5, min_threshold=0.0, max_threshold=1.0, bounds_min=None, bounds_max=None):
    """Computes AO using the density-weighted exponential model [S4, unofficial]."""
    occlusion = 0.0
    inv_total = 1.0 / (num_rays * num_samples)
    for i in range(num_rays):
        direction = sample_uniform_sphere(i)
        offset = (direction[0]*0.01, direction[1]*0.01, direction[2]*0.01)
        sample_pos = (pos[0]+offset[0], pos[1]+offset[1], pos[2]+offset[2])
        for j in range(num_samples):
            sample_pos = (sample_pos[0]+offset[0], sample_pos[1]+offset[1], sample_pos[2]+offset[2])
            if bounds_min is not None:
                if sample_pos[0] < bounds_min[0] or sample_pos[1] < bounds_min[1] or sample_pos[2] < bounds_min[2]:
                    break
                if sample_pos[0] > bounds_max[0] or sample_pos[1] > bounds_max[1] or sample_pos[2] > bounds_max[2]:
                    break
            neighbor_intensity = texture(volume_texture, sample_pos)[0]
            if min_threshold < neighbor_intensity < max_threshold:
                occlusion += -7.0 * neighbor_intensity * inv_total
    return max(0.0, min(1.0, 2.0 * math.exp(occlusion)))

def sample_uniform_sphere(i):
    """Deterministic uniform sphere sampler [G]."""
    phi = 2.0 * math.pi * (i / 10.0)
    cos_theta = 1.0 - 2.0 * ((i + 0.5) / 10.0)
    sin_theta = math.sqrt(max(0.0, 1.0 - cos_theta * cos_theta))
    return (sin_theta * math.cos(phi), sin_theta * math.sin(phi), cos_theta)

def texture(tex, pos):
    """Standard 3D texture lookup returning a vec4 tuple [G]."""
    return (0.5, 0.5, 0.5, 1.0)

def clamp(val, min_val, max_val):
    return max(min_val, min(val, max_val))
```

**Pseudocode (Hemisphere Integration with Tangent Space):**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def compute_ambient_occlusion_hemisphere(pos, normal, volume_texture):
    """Computes AO using cosine-weighted hemisphere sampling [S6, unofficial]."""
    output_color = (0.0, 0.0, 0.0)
    ambient_color = (1.0, 1.0, 1.0)
    constant_color = (0.003, 0.003, 0.003)
    ambient_exponent = 1.3
    max_dist = 24.0

    if abs(normal[2]) > 0.5:
        t0 = (1.0, 0.0, 0.0)
    else:
        t0 = (0.0, 1.0, 0.0)
    dot_val = t0[0]*normal[0] + t0[1]*normal[1] + t0[2]*normal[2]
    t0 = (t0[0] - dot_val*normal[0], t0[1] - dot_val*normal[1], t0[2] - dot_val*normal[2])
    t0 = normalize(t0)
    t1 = cross(normal, t0)

    for _ in range(2):
        blue_noise = (random.random(), random.random())
        dir_local = cosine_sample_hemisphere(blue_noise)
        dir_world = (t0[0]*dir_local[0] + t1[0]*dir_local[1] + normal[0]*dir_local[2],
                     t0[1]*dir_local[0] + t1[1]*dir_local[1] + normal[1]*dir_local[2],
                     t0[2]*dir_local[0] + t1[2]*dir_local[1] + normal[2]*dir_local[2])
        incoming = dir_world[1] * 0.2 + 0.8
        hit_dist = raycast_ambient(pos, dir_world, max_dist, volume_texture)
        t = pow(hit_dist / max_dist, ambient_exponent)
        output_color = (output_color[0] + ambient_color[0] * (incoming * t) + constant_color[0] * (incoming * max(1.0, hit_dist * 0.25)),
                        output_color[1] + ambient_color[1] * (incoming * t) + constant_color[1] * (incoming * max(1.0, hit_dist * 0.25)),
                        output_color[2] + ambient_color[2] * (incoming * t) + constant_color[2] * (incoming * max(1.0, hit_dist * 0.25)))
    return (output_color[0] / 2.0, output_color[1] / 2.0, output_color[2] / 2.0)

def cosine_sample_hemisphere(u):
    """Standard cosine-weighted hemisphere sampler [G]."""
    phi = 2.0 * math.pi * u[0]
    cos_theta = math.sqrt(u[1])
    sin_theta = math.sqrt(max(0.0, 1.0 - cos_theta * cos_theta))
    return (sin_theta * math.cos(phi), sin_theta * math.sin(phi), cos_theta)

def raycast_ambient(pos, dir, max_dist, volume_texture):
    """Simple ray marcher returning distance to first opaque sample or max_dist [G]."""
    step = 0.01
    dist = 0.0
    while dist < max_dist:
        sample_pos = (pos[0]+dir[0]*dist, pos[1]+dir[1]*dist, pos[2]+dir[2]*dist)
        density = texture(volume_texture, sample_pos)[0]
        if density > 0.5:
            return dist
        dist += step
    return max_dist

def normalize(v):
    l = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    if l == 0: return (0.0, 0.0, 0.0)
    return (v[0]/l, v[1]/l, v[2]/l)

def cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])
```

## Subtopics

### [Evans Ambient Occlusion](1083-evans-ambient-occlusion.md)
Evans Ambient Occlusion approximates ambient occlusion by sampling a Signed Distance Field (SDF) along the surface normal to estimate sky visibility. It measures occlusion by comparing the distance field value at sampled points against the actual distance traveled from the surface. It is chosen when an SDF is available and high-performance approximation is needed, differing from ray-traced methods by avoiding explicit ray intersection tests.

### [Incremental Local Ambient Occlusion](1089-incremental-local-ambient-occlusion.md)
Incremental Local Ambient Occlusion (LAO-I) computes ambient lighting by integrating attenuated transfer function density over a local spherical neighborhood around each voxel, rather than using a constant ambient factor or global shadowing. It solves the problem of missing local shadowing and context in direct volume rendering while avoiding global shadows that might hide relevant information. Unlike its siblings, which may compute occlusion in a single pass or use different sampling strategies, LAO-I updates the occlusion result incrementally, processing one ray direction per frame and storing the accumulated result in an ambient light texture using OpenGL blend operations, allowing for user interaction during computation.

### [Solid Angle Early Termination for Ambient Occlusion](1146-solid-angle-early-termination-for-ambient-occlusion.md)
Solid Angle Early Termination for Ambient Occlusion accelerates shadow ray traversal in sparse voxel structures by stopping traversal when a node subtends a solid angle below a specified threshold, effectively using a lower level-of-detail representation for distant points. This results in images that are darker than ground-truth but maintains high quality near-contact occlusion. It is chosen to optimize performance in sparse voxel DAGs or trees.

### [Zhukov Ambient Occlusion](2245-zhukov-ambient-occlusion.md)
Zhukov Ambient Occlusion is an empirical local illumination model that simulates indirect lighting by computing the geometric obscurance of a surface point, representing how open the point is to the environment. It differs from radiosity by measuring the degree of occlusion (lack of secondary light) rather than the intensity of secondary reflections, making it computationally cheaper and aesthetically driven rather than physically correct. It builds on the basic shadow ray concept by approximating the hemisphere integral of visibility weighted by the cosine of the incident angle using a distance-based function $\rho$. It is chosen for precomputed or baked AO where perceptual quality is prioritized over physical correctness.

### [Spatially Cached Raytraced Ambient Occlusion](4106-spatially-cached-raytraced-ambient-occlusion.md)
Spatially Cached Raytraced Ambient Occlusion (SC-RTAO) is an optimization for raytraced ambient occlusion that stores accumulated occlusion values in spatial cells within a hashmap. Since ambient occlusion is view-independent, these values can be accumulated into a cell without reprojection when the camera moves, reducing redundant ray tracing for static geometry across frames. It distinguishes itself from naive RTAO by caching results to avoid redundant ray tracing, and from sibling methods like Evans AO or Zhukov AO by relying on spatial hashing and atomic accumulation rather than different sampling or approximation strategies.

### Ambient Occlusion Field
Ambient Occlusion Field is a storage and reconstruction method where the reciprocal of a quadratic polynomial encodes how ambient occlusion changes with distance [S3, unofficial]. Coefficients are stored in a cube map [S3, unofficial]. It is chosen for real-time applications requiring directional variation of occlusion and the effect an object has on its surroundings [S3, unofficial]. The pitfall is that it requires reconstructing the ambient occlusion factor at runtime, which incurs a performance penalty [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Computational complexity is not constant as it scales with scene complexity, leading to different scenes possibly having very different performance costs [S3, unofficial]. Shooting 64 shadow rays per pixel provides similar quality to standard hemisphere sampling but is faster [S5].
*   **Memory Complexity:** $O(1)$ per pixel for the calculation itself, plus storage for the volume texture or scene acceleration structure [G].
*   **Measured Performance:** In practice, 1 to 2 samples per pixel are often used with denoising to achieve real-time performance [S3, unofficial]. Low sample counts lead to a very noisy image, requiring convolutional denoisers with spatial and temporal components [S3, unofficial].
*   **Strengths:** Physically plausible visibility; view-independent (can be precomputed or cached); works with arbitrary geometry and volumes [S1, unofficial].
*   **Limitations:** Noisy with low sample counts; computationally expensive compared to screen-space methods; scales with scene complexity rather than output resolution [S3, unofficial].
*   **When to use:** When explicit visibility evaluation is needed for dynamic scenes with hardware ray tracing, or when view-independent occlusion is required without screen-space limitations [S3, unofficial]. For precomputed lighting, the original obscurance formulation is preferred [S1, unofficial].
*   **When not to use:** When real-time performance on low-end hardware is critical without denoising, or when the scene is highly dynamic and caching is ineffective [G].

## Background
Ambient Occlusion via Shadow Rays was introduced by Zhukov et al. [Zhukov 1998] and Iones [2003] as an efficient technique for perceptually similar results to global illumination with lower cost [S1, unofficial]. The term "obscurance" was used to describe the lack of secondary reflected light rays [S1, unofficial]. Landis [2002] detailed its use for adding realism to models, and Méndez et al. [2003b] extended it to ray tracing [S1, unofficial]. With the advent of hardware-accelerated ray tracing (DXR, Vulkan RT), it has been implemented as Ray-Traced Ambient Occlusion (RTAO), allowing for the original formulation without approximations [S3, unofficial].

## Sources
[S1] Advanced illumination and view-selection techniques for volume rendering and its application to medical imaging, http://hdl.handle.net/10803/371154, fetched 2026-10-27 (unofficial)
[S2] wangyuehi/VolumeSingleScattering, https://github.com/wangyuehi/VolumeSingleScattering, fetched 2026-10-26 (unofficial)
[S3] Real-Time Ray Traced Voxel Global Illumination, https://doi.org/10.34626/0vdq-7m27, fetched 2026-10-26 (unofficial)
[S4] viljanvr/VisualNifty, https://github.com/viljanvr/VisualNifty, fetched 2026-10-26 (unofficial)
[S5] (PDF) High resolution sparse voxel DAGs - ResearchGate, https://www.researchgate.net/publication/262367808_High_resolution_sparse_voxel_DAGs, fetched 2026-10-27
[S6] TTFH/Voxel-Render, https://github.com/TTFH/Voxel-Render, fetched 2026-10-27 (unofficial)

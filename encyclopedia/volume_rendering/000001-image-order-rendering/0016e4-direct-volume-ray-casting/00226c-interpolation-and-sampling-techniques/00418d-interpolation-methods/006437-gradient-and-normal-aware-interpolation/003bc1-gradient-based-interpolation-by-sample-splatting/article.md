# Gradient-Based Interpolation by Sample Splatting

Also called: First-order Taylor Expansion Interpolation, Gradient-Based Interpolation, Gradient-based Interpolation for Source Radiance

## Overview
Gradient-Based Interpolation by Sample Splatting is a real-time rendering technique for inhomogeneous, single-scattering media that reconstructs source radiance at arbitrary points using values and gradients computed at a sparse set of sample points [S1]. It solves the problem of severe artifacts in volumetric shadows and light shafts caused by sharp shading variations, which standard Radial Basis Function (RBF) interpolation fails to capture with coarse samples [S1]. Unlike RBF methods that assume shading smoothness, this method dynamically distributes samples and uses first-order Taylor expansions to achieve higher accuracy while maintaining real-time performance [S1].

## How it works
The method reconstructs the source radiance field $L_x$ throughout a volume from a sparse set of samples $\{x_j\}$, where each sample $j$ contains a position $x_j$, source radiance $L_{x_j}$, gradient $\nabla L_{x_j}$, and a valid radius $R_j$ [S1]. The reconstruction is performed via sample splatting into a 3D volume texture, followed by a final ray march to compute the observed radiance [S1].

### Inputs and Outputs
*   **Inputs**:
    *   Density field $D(x)$ (scalar volume texture) [S1].
    *   Light source parameters (e.g., point source intensity $I_0$, position $s$) [S1].
    *   Extinction coefficient $\sigma_t$ [S1].
    *   Set of sample points $\{x_j\}$, determined by a dynamic sampling strategy [S1].
    *   User-defined intervals $\Delta_1$ (for radiance evaluation) and $\Delta_2$ (for gradient estimation) [S1].
*   **Outputs**:
    *   3D volume texture containing the interpolated source radiance $L_x$ at every voxel [S1].
    *   Final rendered image $L$ computed via ray marching through the volume texture [S1].

### Data Structures
*   **Sample $j$**:
    *   `x_j`: 3D vector (position in media volume) [S1].
    *   `L_xj`: Scalar (source radiance at $x_j$) [S1].
    *   `grad_L_xj`: 3D vector (gradient of source radiance at $x_j$) [S1].
    *   `R_j`: Scalar (valid radius). Typically set to $3r_j$, where $r_j$ is the culling radius of the corresponding Gaussian center if derived from a density representation [S1].
*   **Volume Texture**: 3D texture storing the accumulated numerator and denominator for the weighted average, and finally the interpolated $L_x$ [S1].

### Steps

1.  **Evaluate Source Radiance and Gradient at Samples**:
    For each sample point $x_j$:
    *   Compute $L_{x_j}$ by tracing a ray from $x_j$ to the light source $s$ [S1].
    *   Discretize the path into intervals of $\Delta_1$ [S1].
    *   Compute $\nabla L_{x_j}$ using central differences at six points surrounding $x_j$ along the X, Y, and Z axes with interval $\Delta_2$ [S1].

2.  **Splat Samples into Volume**:
    *   For each sample $j$, determine its valid sphere defined by $x_j$ and $R_j$ [S1].
    *   Intersect this sphere with each X-Y slice of the volume (assuming +Z is the viewing axis) [S1].
    *   Find the bounding quad of the intersection circle for each slice [S1].
    *   Group these bounding quads by slice [S1].
    *   Render the bounding quads for each slice with alpha blending enabled [S1].
    *   For each pixel covered by a quad, evaluate the weighted approximate radiance and the weighting function, accumulating them into the volume texture [S1].

3.  **Compute Interpolated Source Radiance**:
    *   After splatting all samples, compute $L_x$ at each voxel from the accumulated numerator and denominator [S1].

4.  **Final Ray Marching**:
    *   Perform a ray march along view rays to discretely compute the integral for final radiance $L$, using the interpolated source radiances $L_x$ from the volume texture [S1].

### Formulas

**Source Radiance Evaluation** [S1]:
The source radiance $L_x$ at a point $x$ from a point source $s$ is computed via discrete integration:
$$ L_x = \frac{I_0}{4\pi d_{sx}^2} \exp\left(-\sigma_t \Delta_1 \sum_{u \in \mathbb{U}} D(u)\right) $$
where:
*   $I_0$ is the source intensity.
*   $d_{sx}$ is the distance from the source to point $x$ (the source text denotes this as $d_{sv}$ in the formula block but defines $d_{ab}$ as the distance from $a$ to $b$) [S1].
*   $\mathbb{U} = \{u_k : u_k = x + v k \Delta_1, k = 0, 1, \dots \lfloor \|s-x\|/\Delta_1 \rfloor \}$, with $u_k \in \mathbb{V}$ (volume) [S1].
*   $v = (s - x) / \|s - x\|$ is the ray direction [S1].
*   $D(u)$ is the density at sample point $u$ [S1].

**Gradient Estimation** [S1]:
$$ \nabla L_x = \left( \frac{L_{x+\Delta_2 x} - L_{x-\Delta_2 x}}{2\Delta_2}, \frac{L_{x+\Delta_2 y} - L_{x-\Delta_2 y}}{2\Delta_2}, \frac{L_{x+\Delta_2 z} - L_{x-\Delta_2 z}}{2\Delta_2} \right) $$

**Gradient-Based Interpolation** [S1]:
The source radiance $L_x$ at an arbitrary point $x$ is a weighted average of first-order Taylor approximations from all contributing samples $j$ where $\|x - x_j\| < R_j$:
$$ L_x = \frac{\sum_{j \in S} W_j(x) \left( L_{x_j} + (x - x_j) \cdot \nabla L_{x_j} \right)}{\sum_{j \in S} W_j(x)} $$
where:
*   $S = \{j : \|x - x_j\| < R_j\}$ is the set of samples whose valid sphere covers $x$ [S1].
*   $W_j(x) = R_j / \|x - x_j\|$ is the weighting function [S1].

**Final Radiance** [S1]:
$$ L = \frac{I_0}{d_{sv}^2} \tau_{sv} + \frac{\Omega}{4\pi} \int_{x_{out}}^{x_{in}} D(x) L_x \tau_{xv} dx $$
where the first term is direct transmission and the second is single scattered radiance [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def normalize(v):
    return v / math.sqrt(dot(v, v))

def length(v):
    return math.sqrt(dot(v, v))

def dot(a, b):
    return a.x*b.x + a.y*b.y + a.z*b.z

def is_inside_volume(p, bounds):
    return bounds.min.x <= p.x <= bounds.max.x and \
           bounds.min.y <= p.y <= bounds.max.y and \
           bounds.min.z <= p.z <= bounds.max.z

def evaluate_sample_radiance_and_gradient(sample_x, light_source, density_field, sigma_t, delta1, delta2, volume_bounds):
    direction = normalize(light_source.s - sample_x)
    distance = length(light_source.s - sample_x)
    num_steps = math.floor(distance / delta1)
    accumulated_density = 0.0
    for k in range(num_steps + 1):
        u = sample_x + direction * (k * delta1)
        if is_inside_volume(u, volume_bounds):
            accumulated_density += density_field.sample(u)
    transmittance = math.exp(-sigma_t * delta1 * accumulated_density)
    L_xj = (light_source.I0 / (4 * math.pi * distance**2)) * transmittance

    def get_radiance_at(p):
        d = normalize(light_source.s - p)
        dist = length(light_source.s - p)
        steps = math.floor(dist / delta1)
        acc = 0.0
        for k in range(steps + 1):
            pt = p + d * (k * delta1)
            if is_inside_volume(pt, volume_bounds):
                acc += density_field.sample(pt)
        return (light_source.I0 / (4 * math.pi * dist**2)) * math.exp(-sigma_t * delta1 * acc)

    grad_x = (get_radiance_at(sample_x + vec3(delta2, 0, 0)) - get_radiance_at(sample_x - vec3(delta2, 0, 0))) / (2 * delta2)
    grad_y = (get_radiance_at(sample_x + vec3(0, delta2, 0)) - get_radiance_at(sample_x - vec3(0, delta2, 0))) / (2 * delta2)
    grad_z = (get_radiance_at(sample_x + vec3(0, 0, delta2)) - get_radiance_at(sample_x - vec3(0, 0, delta2))) / (2 * delta2)
    grad_L_xj = vec3(grad_x, grad_y, grad_z)
    return L_xj, grad_L_xj

def splat_and_interpolate(samples, volume_texture, volume_bounds):
    volume_texture.numerator = 0.0
    volume_texture.denominator = 0.0

    for sample in samples:
        x_j = sample.x
        L_xj = sample.L
        grad_L_xj = sample.grad_L
        R_j = sample.R

        z_min = x_j.z - R_j
        z_max = x_j.z + R_j
        for z_slice in range(math.floor(z_min), math.ceil(z_max) + 1):
            if not is_inside_volume(vec3(0, 0, z_slice), volume_bounds):
                continue
            dist_z = abs(z_slice - x_j.z)
            if dist_z >= R_j:
                continue
            r_circle = math.sqrt(R_j**2 - dist_z**2)

            cx, cy = x_j.x, x_j.y
            x_start, x_end = cx - r_circle, cx + r_circle
            y_start, y_end = cy - r_circle, cy + r_circle

            for px in range(math.floor(x_start), math.ceil(x_end) + 1):
                for py in range(math.floor(y_start), math.ceil(y_end) + 1):
                    x_pixel = vec3(px, py, z_slice)
                    dist_sq = dot(x_pixel - x_j, x_pixel - x_j)
                    dist = math.sqrt(dist_sq)
                    if dist < R_j:
                        W_j = R_j / dist
                        displacement = x_pixel - x_j
                        L_approx = L_xj + dot(displacement, grad_L_xj)
                        volume_texture.numerator[px, py, z_slice] += W_j * L_approx
                        volume_texture.denominator[px, py, z_slice] += W_j

    for voxel in volume_texture:
        if volume_texture.denominator[voxel] > 0:
            voxel.L_x = volume_texture.numerator[voxel] / volume_texture.denominator[voxel]
        else:
            voxel.L_x = 0.0

def render_final_image(camera, volume_texture, light_source, density_field, sigma_t, omega, volume_bounds):
    for pixel in camera.screen:
        ray = camera.get_ray(pixel)
        direct_dist = length(light_source.s - camera.position)
        direct_tau = math.exp(-sigma_t * direct_dist)
        direct_term = (light_source.I0 / direct_dist**2) * direct_tau

        scattered_term = 0.0
        step_size = 0.1
        t = camera.near_clip
        while t < camera.far_clip:
            x = ray.origin + ray.direction * t
            if is_inside_volume(x, volume_bounds):
                L_x = volume_texture.sample(x).L_x
                D_x = density_field.sample(x)
                tau_xv = math.exp(-sigma_t * t)
                scattered_term += D_x * L_x * tau_xv * step_size
            t += step_size
        scattered_term *= (omega / (4 * math.pi))
        pixel.color = direct_term + scattered_term
```

### Parameters
*   $\Delta_1$: User-defined step size for volume tracing to compute $L_x$. Controls precision of radiance evaluation [S1].
*   $\Delta_2$: User-defined step size for numerical gradient estimation. Controls precision of gradient calculation [S1].
*   $R_j$: Valid radius for sample $j$. Set to $3r_j$ where $r_j$ is the culling radius of the corresponding Gaussian center if derived from density representation [S1].

### Pitfalls
*   **Sharp Shading Variations**: RBF-based methods fail to capture fast radiance variations near point sources with coarse sparse samples, producing severe artifacts (e.g., light shafts, volumetric shadows) [S1]. Gradient-based interpolation mitigates this but requires sufficient sample density in high-frequency regions.
*   **Dynamic Sampling**: The method relies on a dynamic sampling strategy to minimize shading error. Static sampling based on density distributions may not be sufficient for high-frequency lighting [S1].

## Operating characteristics
*   **Time Complexity**: Real-time performance is achieved by parallelizing sample radiance evaluation and splatting on the GPU [S1]. The complexity depends on the number of samples and the volume resolution [S1].
*   **Memory Complexity**: Requires storing the 3D volume texture for interpolated source radiance and the density field [S1].
*   **Performance**: Renders at 23.4 fps with dynamic lighting [S1].
*   **Accuracy**: Relative error of 4.3% compared to 14.7% for RBF-based interpolation at comparable performance levels [S1].
*   **Strengths**: Captures all-frequency shading effects (glows, light shafts, volumetric shadows) in real-time; no precomputation of light transport needed; supports dynamic lighting and scene changes [S1].
*   **Limitations**: Assumes single scattering; accuracy depends on the dynamic sampling strategy; requires careful tuning of $\Delta_1$ and $\Delta_2$ [S1].

## Background
The method was proposed to render inhomogeneous, single-scattering media with sharp shading variations in real-time [S1]. It builds on the idea of using gradients for interpolation, a concept also explored in irradiance volumes for games [S2, unofficial]. The method addresses the limitations of RBF-based interpolation, which struggles with high-frequency illumination [S1].

## Sources
[S1] Gradient‐based Interpolation and Sampling for Real‐time Rendering of Inhomogeneous, Single‐scattering Media, https://doi.org/10.1111/j.1467-8659.2008.01343.x, fetched 2026-10-27
[S2] PDF Irradiance Volumes for Games, https://chrisoat.com/papers/Oat_GDC2005_IrradianceVolumesForGames.pdf, fetched 2026-10-28 (unofficial)

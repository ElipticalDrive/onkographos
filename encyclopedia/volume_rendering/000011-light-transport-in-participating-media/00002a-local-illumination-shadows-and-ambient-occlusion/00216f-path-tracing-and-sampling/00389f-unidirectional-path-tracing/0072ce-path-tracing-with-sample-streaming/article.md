# Path Tracing with Sample Streaming

Also called: Streaming Path Tracing

## Overview
Path Tracing with Sample Streaming is a unidirectional path tracing algorithm that maintains a single active ray alternating between scattering and shadow states, using Woodcock tracking for distance sampling and sample streaming for batch inference [S1]. It decouples sample coordinate computation from shading logic to optimize GPU memory coalescing when evaluating high-cost volume representations [S1].

## How it works
The method implements a unidirectional path tracer where each ray alternates between a scattering state (propagating through the medium) and a shadow state (estimating transmittance to light sources) [S1]. The core design separates the `sample` function, which computes the next interaction coordinate and handles state transitions, from the `shade` function, which handles throughput accumulation, Russian Roulette, and volume boundary checks [S1].

### Inputs and Outputs
*   **Inputs**: A set of primary rays; a volume representation capable of evaluating extinction coefficient $\sigma_t(\mathbf{x})$ and phase function $p(\mathbf{x}, \omega_i, \omega_o)$; light source positions and intensities [S1].
*   **Outputs**: Accumulated pixel colors [S1].

### Data Structures
The implementation uses a Structure-of-Arrays (SoA) layout for rays to facilitate coalesced global memory accesses [S1]. Key fields per ray include: `org` (origin), `next_coordinate` (last hit point), `throughput` (accumulated radiance weight), `shadow` (boolean state flag), and `valid` (active status) [S1].

### Woodcock Tracking
Distance sampling uses Woodcock (delta) tracking [S1]. Given a maximum extinction coefficient $\mu_{\max}$ and uniform random variables $\zeta, \xi \sim U[0,1]$, a candidate distance is computed as:
$$t = -\frac{\ln(1-\zeta)}{\mu_{\max}}$$
A real collision occurs if $\xi < \frac{\sigma_t(\mathbf{x} + t\omega)}{\mu_{\max}}$; otherwise it is a null collision and the loop repeats [S1]. If the ray exits the volume without a real collision, the function returns `INVALID` [S1].

### Algorithm Steps
1. **Initialization**: Initialize rays with origin, direction, `throughput = 1`, `shadow = false`, and `valid = true` [S1].
2. **Sample Coordinate (`sample` function)**: If `ray.has_hit(t)` is true, set `ray.next_coordinate = ray.at(t)` and return `true` [S1]. If `ray.shadow` is true, compute direct lighting transmittance to the light source using Woodcock tracking, set `ray.shadow = false`, re-generate a scattering coordinate via Woodcock tracking, and if a hit is found, update `ray.next_coordinate` and return `true` [S1]. Otherwise return `false` [S1].
3. **Shade and Advance (`shade` function)**: If `ray.is_null_collision()` is true, return `true` (ray terminated) [S1]. If `ray.shadow` is true, set `ray.shadow = false` [S1]. Else, apply Russian Roulette; if terminated, return `false` [S1]. Update `ray.throughput *= phase_function(params, ray)` [S1]. Advance `ray.org = ray.next_coordinate` [S1]. Set `ray.shadow = true` [S1]. Return `ray.intersect_volume()` to check volume bounds [S1].
4. **Main Loop**: Iterate while `ray.valid`. Call `sample()`. If it returns `true`, save ray state; else accumulate pixel color and terminate [S1]. Call `shade()`. If it returns `true`, terminate; else continue [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def woodcock_track(ray, mu_max):
    """Generates a sample distance using Woodcock tracking."""
    while True:
        zeta = random.uniform(0, 1)
        xi = random.uniform(0, 1)
        t = -math.log(1 - zeta) / mu_max
        x = ray.org + t * ray.direction
        if xi < ray.volume_sigma_t(x) / mu_max:
            return t  # Real collision
        # Null collision: loop repeats
    return float('inf')  # Exited volume

def russian_roulette(ray):
    """Terminates ray with probability 1 - max(throughput). Scales throughput by 1/max(throughput) if survived [G]."""
    p = max(ray.throughput)
    if p == 0:
        return True
    if random.uniform(0, 1) < 1 - p:
        return True
    ray.throughput /= p
    return False

def compute_direct_lighting(ray, light):
    """Estimates transmittance to a light source using Woodcock tracking."""
    t_light = woodcock_track(ray, light.mu_max)
    if t_light != float('inf'):
        ray.throughput *= math.exp(-ray.volume_sigma_t(ray.org + t_light * ray.direction) * t_light)

def phase_function(params, ray):
    """Returns scattering probability/density for the current direction."""
    return params.phase(ray.direction, ray.next_direction)

def intersect_volume(ray):
    """Checks if ray origin is inside the volume bounding box."""
    return ray.volume_bounds.contains(ray.org)

def sample_streaming(ray):
    """Computes the next sample coordinate and handles shadow-to-scattering transition."""
    if ray.has_hit():
        t = ray.get_hit_distance()
        ray.next_coordinate = ray.at(t)
        return True
    if ray.shadow:
        compute_direct_lighting(ray, ray.light_source)
        ray.shadow = False
        t = woodcock_track(ray, ray.mu_max)
        if t != float('inf'):
            ray.next_coordinate = ray.at(t)
            return True
    return False

def shade_streaming(params, ray):
    """Handles throughput, Russian Roulette, and state transitions."""
    if ray.is_null_collision():
        return True
    if ray.shadow:
        ray.shadow = False
    else:
        if russian_roulette(ray):
            return False
        ray.throughput *= phase_function(params, ray)
        ray.org = ray.next_coordinate
        ray.shadow = True
    return intersect_volume(ray)

def render_kernel(params, rays):
    """Main streaming loop."""
    for ray in rays:
        ray.throughput = 1.0
        ray.shadow = False
        ray.valid = True
        while ray.valid:
            has_hit = sample_streaming(ray)
            if has_hit:
                save_ray_state(params, ray)
            else:
                accumulate_pixel_color(params, ray)
                ray.valid = False
                break
            done = shade_streaming(params, ray)
            if done:
                ray.valid = False
```

### Parameters and Edge Cases
*   **$\mu_{\max}$**: The maximum extinction coefficient in the volume. Must be $\ge \max(\sigma_t(\mathbf{x}))$ [S1].
*   **Null Collisions**: If Woodcock tracking returns a null collision, the tracking loop repeats until a real collision or volume exit occurs [S1].
*   **Russian Roulette**: Used to terminate paths with low throughput [S1].
*   **Precision and Boundaries**: Floating-point precision in tracking and boundary intersection handling are not given in the sources.

## Operating characteristics
*   **Time Complexity**: $O(N \cdot L)$, where $N$ is the number of rays and $L$ is the average path length [S1]. The cost per step is dominated by volume evaluation $\sigma_t(\mathbf{x})$ and phase function evaluation [S1].
*   **Memory Complexity**: $O(N)$ for the SoA ray buffer [S1].
*   **Performance**: Optimized for neural volume representations where evaluation is expensive; separating `sample` and `shade` kernels improves GPU occupancy and memory coalescing [S1].
*   **Strengths**: Efficient batched inference, unified loop for scattering and shadowing, correct handling of volumetric interactions [S1].
*   **Limitations**: Requires careful tuning of $\mu_{\max}$; variance can be high in dense media [S1].
*   **When to use**: High-cost volume representations like neural radiance fields or multi-resolution hash encodings [S1].
*   **When not to use**: Simple homogeneous media where analytical solutions exist [S1].

## Background
The method was introduced in the context of volume rendering with multi-resolution hash encoding to address the computational cost of neural volume representations [S1]. It builds on standard unidirectional path tracing principles but adapts the loop structure to support sample streaming and state alternation [S1]. The approach was verified through pixel-wise comparison with a reference mega-kernel implementation [S1].

## Sources
[S1] Interactive Volume Visualization via Multi-Resolution Hash Encoding, https://arxiv.org/abs/2207.11620, fetched 2026-10-26

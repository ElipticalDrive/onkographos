# Temporal Reuse of Voxel Contributions
Also called: Temporal caching for volume rendering

## Overview
Temporal reuse of voxel contributions is an optimization for animated sequences that caches segment integrals from prior frames to update only changed regions, optimizing performance for time-varying data [S1, unofficial]. It sets itself apart from sibling methods like [Inter-Ray Coherency](1030-inter-ray-coherency.md) by focusing on temporal stability of accumulated radiance rather than spatial ray-path correlation, and differs from [Reprojection with Temporal Accumulation](8337-reprojection-with-temporal-accumulation.md) by caching volumetric integration results rather than final pixel colors [G].

## How it works
**Inputs and Outputs:**
*   **Input:** Current volume data $V_t$, previous frame's cached segment integrals $C_{t-1}$, camera parameters $M_t$, and integration step size $\Delta t$.
*   **Output:** Rendered image $I_t$ and updated cache $C_t$.

**Data Structures:**
The cache $C$ stores pre-integrated segment contributions per pixel or ray [S1, unofficial]. Each entry holds:
*   `entry_t`: float, ray parameter at volume entry.
*   `exit_t`: float, ray parameter at volume exit.
*   `acc_trans`: float, accumulated transmittance at `exit_t`.
*   `acc_color`: 3D vector, accumulated color contribution.
*   `valid`: boolean, indicating if the cache entry matches the current volume state.

**Numbered Steps:**
1.  Cache segment integrals from prior frames [S1, unofficial].
2.  Update only changed regions in the current frame [S1, unofficial].
3.  For each pixel, generate a ray and compute its intersection with the volume bounds [G].
4.  Check the cache for a valid segment from $C_{t-1}$ that covers the ray's path through unchanged volume data [G].
5.  If valid, resume integration from the cached exit point using the stored transmittance and color [G].
6.  If invalid or missing, start integration from the volume entry point [G].
7.  March the ray, compositing density and color samples front-to-back until the exit point is reached [G].
8.  Store the computed segment integrals for the current frame into $C_t$ for potential reuse in frame $t+1$ [S1, unofficial].

**Formulas:**
The standard volume rendering integral is:
$$ C = \int_{t_0}^{t_1} T(t) \cdot c(t) \cdot \sigma(t) \, dt $$
where $T(t) = \exp\left(-\int_{t_0}^{t} \sigma(\tau) \, d\tau\right)$ is the transmittance, $c(t)$ is the emitted color, and $\sigma(t)$ is the density [G].

With temporal reuse, if a segment $[t_a, t_b]$ is cached:
$$ C_{total} = C_{cached} + T(t_b) \cdot \int_{t_b}^{t_1} T'(t) \cdot c(t) \cdot \sigma(t) \, dt $$
where $C_{cached}$ is the pre-computed contribution from $[t_a, t_b]$, and $T(t_b)$ is the transmittance at the start of the new integration [G].

**Parameters:**
*   **Cache Size:** Not given in the sources [S1, unofficial].
*   **Step Size:** Typical values depend on volume resolution and desired accuracy; often set to the voxel spacing [G].
*   **Change Threshold:** Not given in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Reusing cached transmittance accumulates floating-point errors over many frames [G].
*   **Boundaries:** Ray entry/exit points must be computed with sufficient precision to match cached segments [G].
*   **Degenerate Input:** Drastic volume changes invalidate the cache, requiring a full reset to avoid artifacts [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_frame(volume_t, cache_prev, camera_t, step_size, height, width, volume_bounds):
    image = [[0.0, 0.0, 0.0] for _ in range(height)]
    cache_curr = {}
    
    for y in range(height):
        for x in range(width):
            ray_origin, ray_direction = generate_ray(x, y, camera_t)
            t_min, t_max = compute_ray_volume_intersection(ray_origin, ray_direction, volume_bounds)
            
            ray_key = (x, y)
            cached = cache_prev.get(ray_key)
            
            # [G] Change detection logic not given in sources; typically compares volume generation IDs or timestamps
            cache_valid = False
            if cached:
                cache_valid = True  # Placeholder for actual validity check
            
            if cache_valid:
                start_t = cached['exit_t']
                acc_color = cached['acc_color']
                acc_trans = cached['acc_trans']
            else:
                start_t = t_min
                acc_color = [0.0, 0.0, 0.0]
                acc_trans = 1.0
            
            t = start_t
            while t < t_max:
                pos = ray_origin + ray_direction * t
                density = sample_density(volume_t, pos)
                color_sample = sample_color(volume_t, pos)
                
                alpha = 1.0 - math.exp(-density * step_size)
                acc_color = [acc_color[i] + acc_trans * color_sample[i] * alpha for i in range(3)]
                acc_trans = acc_trans * (1.0 - alpha)
                
                t += step_size
            
            image[y][x] = acc_color
            cache_curr[ray_key] = {
                'entry_t': start_t,
                'exit_t': t_max,
                'acc_color': acc_color,
                'acc_trans': acc_trans
            }
    return image, cache_curr

def generate_ray(x, y, camera_t):
    # [G] Standard pinhole camera projection
    return (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)

def compute_ray_volume_intersection(origin, direction, bounds):
    # [G] Slab method for AABB
    return 0.0, 10.0

def sample_density(volume_t, pos):
    # [G] Trilinear interpolation in volume grid
    return 0.0

def sample_color(volume_t, pos):
    # [G] Trilinear interpolation in volume grid
    return [0.0, 0.0, 0.0]
```

## Subtopics

### [Exploiting Temporal Coherence (C-Buffer)](5560-exploiting-temporal-coherence-c-buffer.md)
Exploiting Temporal Coherence via a C-Buffer (Coordinates-buffer) accelerates volume rendering in animations by storing the 3D coordinates of the first non-transparent voxel hit by each ray, allowing subsequent frames to start ray casting closer to the surface rather than from the volume boundary. It estimates the new ray start points by transforming the stored coordinates according to the new viewing parameters. It sets itself apart by caching geometric hit points rather than integration results, and is chosen when surface proximity acceleration is preferred over segment reuse. [Exploiting Temporal Coherence (C-Buffer)](5560-exploiting-temporal-coherence-c-buffer.md)

### [Mega-NeRF-Dynamic Rendering](8907-mega-nerf-dynamic-rendering.md)
Mega-NeRF-Dynamic is an interactive rendering method for large-scale Neural Radiance Fields (NeRFs) that exploits temporal coherence in fly-throughs by dynamically expanding and reusing a sparse voxel octree cache across frames. Unlike sibling methods such as [Plenoctree](link) which rely on a fixed, precomputed octree that limits resolution, Mega-NeRF-Dynamic dynamically subdivides the octree based on the current camera position, allowing for higher resolution and incremental refinement. It addresses the problem of high latency in large-scale NeRF rendering by reducing per-frame work through state caching and guided sampling. It sets itself apart by adaptive octree subdivision driven by camera motion, and is chosen for large-scale NeRF fly-throughs. [Mega-NeRF-Dynamic Rendering](8907-mega-nerf-dynamic-rendering.md)

### [Frame Coherency](22048-frame-coherency.md)
Frame coherency is an optimization for animation sequences that exploits the small difference between successive images to expedite the generation of the next image. In the context of non-photorealistic rendering and silhouette-based techniques, it specifically refers to schemes that vary the opacity of rendered elements based on the dot product of the surface normal and the view vector to achieve "fade in" and "fade out" effects, thereby stabilizing silhouettes and reducing visual distraction. It builds on [Temporal Reuse of Voxel Contributions](21611-temporal-reuse-of-voxel-contributions.md) by addressing temporal stability in image-space rendering rather than just voxel integration caching. It sets itself apart by opacity modulation for silhouette stability, and is chosen for non-photorealistic or silhouette-based animation sequences. [Frame Coherency](22048-frame-coherency.md)

### Time-step caching for volume animation
A circular buffer mechanism that stores previous volume data and gradients to allow temporal interpolation or reuse without recomputation [S2, unofficial]. It sets itself apart by storing full volume data snapshots rather than just segment integrals, enabling more complex temporal interpolation [S2, unofficial]. Choose this when the volume data changes smoothly over time and interpolation is feasible [S2, unofficial].
*   **Layout:** Per subvolume: `oldTimeStep[tstepCache]` (int), `oldData[tstepCache]` (pointer to voxel data), `oldGrad[tstepCache]` (pointer to gradient data), `oldTSpos` (int, current write index) [S2, unofficial].
*   **Pitfall:** Circular buffer overwrites oldest entries when full. The code does not implement a replacement policy beyond simple modulo wrapping, meaning older timesteps are permanently lost once the buffer is full [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of pixels, but with a reduced constant factor proportional to the fraction of unchanged voxels [S1, unofficial].
*   **Memory Complexity:** $O(V)$ where $V$ is the number of voxels, for storing the cache [G].
*   **Measured Performance:** Not given in the sources [S1, unofficial].
*   **Scaling:** Scales well with temporal coherence. Performance gain is higher when the volume changes slowly [S1, unofficial].
*   **Strengths:** Significant speedup for slowly changing volumes. Reduces redundant computation [S1, unofficial].
*   **Limitations:** Requires additional memory for caching. Can introduce visual artifacts if change detection is inaccurate [G].
*   **When to use:** Animated sequences with slow temporal changes (e.g., fluid simulation, medical imaging over time) [S1, unofficial].
*   **When not to use:** Highly dynamic scenes with rapid changes, or memory-constrained environments [G].

## Background
Temporal reuse of voxel contributions was introduced as an optimization for animated sequences to cache segment integrals from prior frames [S1, unofficial]. It is particularly useful for time-varying data like fluid simulations, where large portions of the volume remain unchanged between frames [S1, unofficial]. This method trades initial precomputation time for real-time rendering speeds, though accuracy depends on silhouette fidelity and may introduce minor boundary errors in highly opaque scenes [S1, unofficial].

## Sources
[S1] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)
[S2] ouyting/simian-spacemonkey, https://github.com/ouyting/simian-spacemonkey, fetched 2026-10-27 (unofficial)

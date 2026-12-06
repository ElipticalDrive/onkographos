# Binary Ray Casting


## Overview
Binary Ray Casting is a direct volume rendering method for generating images of surfaces within binary volumometric data without explicit boundary detection or hidden-surface removal [S1, unofficial]. It distinguishes itself from higher-order interpolation methods by using zero-order interpolation, where voxel values are treated as discrete constants (0 or 1) rather than continuous fields [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A binary volumetric dataset $V$ where $V(\mathbf{i}) \in \{0, 1\}$ for voxel indices $\mathbf{i}$ [S1, unofficial].
- Input: Camera parameters (origin $\mathbf{o}$, direction $\mathbf{d}$, image plane resolution) [G].
- Output: A 2D image where each pixel is colored based on the first surface intersection [S1, unofficial].

**Data Structures:**
- The volume is stored as a 3D array of binary values (0 for background, 1 for object) [S1, unofficial].

**Steps:**
1. For each pixel, define the ray in world space as $r(t) = \mathbf{o} + t\mathbf{d}$ [G].
2. Compute the entry and exit parameters $t_{\text{entry}}$ and $t_{\text{exit}}$ where the ray intersects the volume bounding box [G].
3. Initialize the ray parameter $t = t_{\text{entry}}$ and the step size $\Delta t$ [G].
4. While $t \le t_{\text{exit}}$:
    a. Compute the sample position $\mathbf{p} = r(t)$ [G].
    b. Map $\mathbf{p}$ to the nearest voxel index $\mathbf{i}$ using floor operations (zero-order interpolation) [S1, unofficial].
    c. Retrieve the value $v = V(\mathbf{i})$ [S1, unofficial].
    d. If $v = 1$ and the previous value was $0$, a surface intersection is detected [S1, unofficial].
    e. Compute the surface normal $\mathbf{n}$ at $\mathbf{p}$ using finite differences on the discrete field [G].
    f. Shade the pixel using a local lighting model with $\mathbf{n}$ [G].
    g. Break the loop.
5. If no intersection is found within the volume bounds, color the pixel as background [G].

**Parameters:**
- Step size $\Delta t$: Not given in the sources. Typical implementations use a fraction of the voxel size to balance accuracy and performance [G].
- Threshold: Values of $0$ are background; values of $1$ are object [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Aliasing:** Zero-order interpolation causes significant aliasing (stair-stepping) artifacts, especially at oblique angles [S1, unofficial].
- **Thin Structures:** If the object thickness is smaller than the step size, the surface may be missed entirely [G].
- **Precision:** Floating-point errors in ray traversal may cause missed voxels if $\Delta t$ is not chosen carefully relative to voxel size [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def binary_ray_casting(volume, cam_origin, cam_direction, img_w, img_h):
    # volume: dict with 'data' (3D array of 0/1), 'origin' (3D tuple), 'voxel_size' (float), 'dims' (3D tuple)
    import math
    import numpy as np

    def ray_box_intersect(ro, rd, box_min, box_max):
        t_min, t_max = -math.inf, math.inf
        for i in range(3):
            if rd[i] == 0:
                if ro[i] < box_min[i] or ro[i] > box_max[i]:
                    return None, None
            else:
                t1 = (box_min[i] - ro[i]) / rd[i]
                t2 = (box_max[i] - ro[i]) / rd[i]
                t_min = max(t_min, min(t1, t2))
                t_max = min(t_max, max(t1, t2))
        if t_max < 0 or t_min > t_max:
            return None, None
        return t_min, t_max

    def sample_volume(pos, data, vol_origin, vs):
        idx = [int(math.floor((pos[i] - vol_origin[i]) / vs)) for i in range(3)]
        if any(idx[i] < 0 or idx[i] >= data.shape[i] for i in range(3)):
            return 0
        return data[idx[0], idx[1], idx[2]]

    def compute_normal(pos, data, vol_origin, vs):
        grad = [0.0, 0.0, 0.0]
        for i in range(3):
            p_plus = [pos[j] + (vs if j == i else 0) for j in range(3)]
            p_minus = [pos[j] - (vs if j == i else 0) for j in range(3)]
            grad[i] = sample_volume(p_plus, data, vol_origin, vs) - sample_volume(p_minus, data, vol_origin, vs)
        mag = math.sqrt(sum(g*g for g in grad))
        if mag == 0:
            return [0.0, 0.0, 1.0]
        return [g/mag for g in grad]

    image = np.zeros((img_h, img_w, 3))
    vol_origin = volume['origin']
    vs = volume['voxel_size']
    dims = volume['dims']
    data = volume['data']
    box_min = vol_origin
    box_max = [vol_origin[i] + dims[i] * vs for i in range(3)]

    for y in range(img_h):
        for x in range(img_w):
            ray_o, ray_d = cam_origin, cam_direction
            t_entry, t_exit = ray_box_intersect(ray_o, ray_d, box_min, box_max)
            if t_entry is None:
                continue

            t = t_entry
            step = vs * 0.5
            prev_val = 0

            while t <= t_exit:
                pos = [ray_o[i] + t * ray_d[i] for i in range(3)]
                val = sample_volume(pos, data, vol_origin, vs)

                if prev_val == 0 and val == 1:
                    normal = compute_normal(pos, data, vol_origin, vs)
                    light_dir = [0.0, 0.0, 1.0]
                    diff = max(0.0, sum(normal[i]*light_dir[i] for i in range(3)))
                    image[y, x] = [diff, diff, diff]
                    break

                prev_val = val
                t += step

    return image
```

## Subtopics

### [Ray Marching with Adaptive Step Size](19509-ray-marching-with-adaptive-step-size.md)
Uses variable step sizes to improve performance and accuracy. Choose when the object has varying density or complexity.

### [Intersection Refinement and Search](22010-intersection-refinement-and-search.md)
Provides methods to refine the intersection point after a coarse step. Choose when higher precision is needed than zero-order interpolation allows.

## Operating characteristics
- **Time Complexity:** $O(N \cdot S)$, where $N$ is the number of pixels and $S$ is the average number of steps per ray [G].
- **Memory Complexity:** $O(V)$, where $V$ is the volume size [G].
- **Strengths:** Simple implementation; no preprocessing required; fast for binary data; no boundary extraction overhead [S1, unofficial].
- **Limitations:** High aliasing artifacts due to zero-order interpolation [S1, unofficial]; sensitive to step size [G]; cannot represent smooth surfaces or gradients [G].
- **When to use:** Binary datasets where speed is critical and visual quality (aliasing) is acceptable [G].
- **When not to use:** Continuous scalar fields; high-quality rendering requirements; thin structures smaller than step size [G].

## Background
Binary Ray Casting was developed to generate images of surfaces in binary volumetric data without the need for explicit boundary detection and hidden-surface removal [S1, unofficial]. It is classified as a direct volume rendering algorithm using zero-order interpolation [S1, unofficial]. It is often compared with Discrete Ray Casting, which uses a 3D Bresenham-like algorithm to traverse a discrete representation of the ray [S1, unofficial]. The method is relevant in medical and scientific visualization where data is often thresholded into binary masks (e.g., bone vs. tissue) [S2].

## Sources
[S1] Volume Rendering, https://www.cs.unh.edu/~cs880/visualization/Celebi-Volume%20Rendering.pdf, fetched 2026-10-26 (unofficial)
[S2] graphXDoses/VolumeInspector, https://github.com/graphXDoses/VolumeInspector, fetched 2026-10-28

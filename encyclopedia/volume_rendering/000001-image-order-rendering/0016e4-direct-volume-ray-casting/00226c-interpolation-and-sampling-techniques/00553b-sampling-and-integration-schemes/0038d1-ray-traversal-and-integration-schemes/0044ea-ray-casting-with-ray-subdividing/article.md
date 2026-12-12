# Ray Casting with Ray Subdividing

Also called: Adaptive Ray Splitting, Adaptive Ray Subdivision, Adaptive refinement, Ray Splitting for Perspective Rendering, Ray Subdividing

## Overview
Ray Casting with Ray Subdividing is a direct volume rendering technique for perspective projection that addresses the nonuniform sampling rate and undersampling inherent in ray divergence [S1][S2, unofficial][S3, book]. As perspective rays diverge from the eye, sampling density decreases with distance, causing severe aliasing and the erroneous omission of small objects [S1]. The method splits rays in more distant volume slices to maintain a proper sampling rate, serving as the raycasting equivalent to Elliptical Weighted Average (EWA) splatting or kernel stretching [S2, unofficial][S3, book]. It avoids the computational waste and near-field blurring of naive uniform oversampling by ensuring the entire volume is sampled within user-specified limits [S1].

## How it works
**Inputs:**
- Volume dataset $V$ with spatial resolution [G].
- Camera parameters: eye position $E$, view direction, field of view (FOV), and near/far clipping planes [G].
- Target image resolution (width $W$, height $H$) [G].
- Sampling criteria: maximum allowable ray divergence or minimum sampling density threshold [S1].

**Outputs:**
- Final color and opacity for each pixel in the image [G].

**Data Structures:**
- **Ray Queue/Tree:** A hierarchical structure where each node represents a ray segment [G]. The root is the primary ray per pixel [G]. Children are generated when a ray is split [G]. Each node stores origin, direction, length/distance from eye, and accumulated color/opacity [G].

**Steps:**
1. **Initialize Primary Rays:** For each pixel $(u, v)$ in the image, compute the primary ray origin $E$ and direction $D$ based on perspective projection [G].
2. **Traverse Volume:** Cast the ray through the volume [G]. Determine the entry and exit points of the ray within the volume bounding box [G].
3. **Check Sampling Density:** As the ray progresses, calculate the local sampling density [G]. This is determined by the distance from the eye $d$ and the pixel footprint size [G]. When rays draw away from each other and the sampling density falls, the solution is to divide the ray [S4, unofficial].
4. **Split Ray:** If the sampling density falls below the threshold, divide the current ray segment into two or more sub-rays to maintain the proper sampling rate [S2, unofficial][S3, book]. Add the new sub-rays to the active ray queue/tree [G].
5. **Merge Results:** When rays are split, the results (color and opacity) from the child rays are merged back into the parent ray's accumulation buffer using front-to-back compositing [G].
6. **Repeat:** Continue traversing and splitting until the ray exits the volume or the sampling criteria are met for the remaining path [G].
7. **Composite:** For pixels with multiple rays (due to splitting), combine the contributions from all ray segments to produce the final pixel color [G].

**Formulas:**
- **Sampling Limit:** The volume must be sampled within user-specified limits to prevent undersampling [S1].
- **Ray Spacing:** The lateral distance between adjacent rays increases linearly with distance from the eye under perspective projection [G].

**Parameters:**
- **Split Threshold:** The maximum allowed distance between rays relative to voxel size. Not given in the sources.
- **Max Split Depth:** Limit to prevent infinite recursion. Not given in the sources.

**Edge Cases and Pitfalls:**
- **Precision:** Floating-point errors in ray origin and direction can accumulate, especially with deep splitting [G]. Use double precision for ray origins if available [G].
- **Boundary Conditions:** Ensure split rays do not miss volume boundaries due to discretization errors [G]. Expand the volume bounding box slightly or use robust ray-box intersection [G].
- **Degenerate Input:** If the volume is extremely thin or the camera is very close, splitting may become excessive [G]. Implement a minimum ray length or maximum split count [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Ray:
    def __init__(self, origin, direction, length):
        self.origin = origin
        self.direction = direction
        self.length = length

def length(v):
    return math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)

def create_ray_from_pixel(camera, u, v):
    # Standard perspective ray generation from camera parameters [G]
    # The sources do not specify the exact projection matrix derivation [G]
    fov_rad = math.radians(camera.fov)
    aspect = camera.width / camera.height
    ndc_x = (u / camera.width - 0.5) * 2.0 * aspect
    ndc_y = (v / camera.height - 0.5) * 2.0
    dist = camera.near_clip / math.tan(fov_rad / 2.0)
    direction = (ndc_x * dist, ndc_y * dist, -dist)
    norm_dir = (direction[0]/length(direction), direction[1]/length(direction), direction[2]/length(direction))
    return Ray(camera.eye, norm_dir, camera.far_clip)

def intersect_volume(ray, bbox):
    # Standard slab method for axis-aligned bounding box [G]
    t_min, t_max = 0.0, ray.length
    for i in range(3):
        if abs(ray.direction[i]) < 1e-8:
            if ray.origin[i] < bbox.min[i] or ray.origin[i] > bbox.max[i]:
                return None, None
        else:
            t1 = (bbox.min[i] - ray.origin[i]) / ray.direction[i]
            t2 = (bbox.max[i] - ray.origin[i]) / ray.direction[i]
            t_min = t1 if t1 > t_min else t_min
            t_max = t2 if t2 < t_max else t_max
    if t_min > t_max:
        return None, None
    return t_min, t_max

def calculate_step_size(dist_from_eye, voxel_size, near_clip):
    # Step size scales with distance to maintain constant screen-space footprint [G]
    return voxel_size * (dist_from_eye / near_clip)

def needs_splitting(step_size, threshold):
    return step_size > threshold

def split_ray(ray, step_size, threshold):
    # Split into two rays with half the step size [G]
    half_step = step_size / 2.0
    r1 = Ray(ray.origin, ray.direction, half_step)
    r2 = Ray((ray.origin[0] + ray.direction[0]*half_step, ray.origin[1] + ray.direction[1]*half_step, ray.origin[2] + ray.direction[2]*half_step), ray.direction, half_step)
    return [r1, r2]

def traverse_ray_segment(ray, t_entry, t_exit, step_size, volume):
    # Sample volume along ray segment, return accumulated color and opacity [G]
    color = [0.0, 0.0, 0.0, 0.0]
    t = t_entry
    while t < t_exit:
        sample_point = (ray.origin[0] + ray.direction[0]*t, ray.origin[1] + ray.direction[1]*t, ray.origin[2] + ray.direction[2]*t)
        c, a = volume.sample(sample_point)
        color = front_to_back_composite(color, c, a)
        t += step_size
    return color, color[3]

def front_to_back_composite(accum, new_c, new_a):
    # Standard front-to-back alpha blending [G]
    out = [0.0, 0.0, 0.0, 0.0]
    for i in range(3):
        out[i] = accum[i] + new_c[i] * new_a * (1.0 - accum[3])
    out[3] = accum[3] + new_a * (1.0 - accum[3])
    return out

def ray_cast_with_subdivision(volume, camera, pixel_u, pixel_v):
    ray = create_ray_from_pixel(camera, pixel_u, pixel_v)
    ray_queue = [ray]
    accumulated_color = [0.0, 0.0, 0.0, 0.0]
    threshold = volume.resolution.voxel_size

    while ray_queue:
        current_ray = ray_queue.pop()
        dist_from_eye = length(current_ray.origin - camera.eye)
        step_size = calculate_step_size(dist_from_eye, volume.resolution.voxel_size, camera.near_clip)

        t_entry, t_exit = intersect_volume(current_ray, volume.bbox)
        if t_entry is None:
            continue

        if needs_splitting(step_size, threshold):
            sub_rays = split_ray(current_ray, step_size, threshold)
            ray_queue.extend(sub_rays)
            continue

        color, opacity = traverse_ray_segment(current_ray, t_entry, t_exit, step_size, volume)
        accumulated_color = front_to_back_composite(accumulated_color, color, opacity)

    return accumulated_color
```

## Subtopics

### Adaptive Ray Splitting
Focuses on the dynamic adjustment of ray density based on distance [G]. Chosen when perspective projection causes significant sampling gaps [S1].

### EWA Splatting Equivalent
The conceptual link to object-order methods [G]. Provides the raycasting counterpart to EWA splatting and kernel stretching [S2, unofficial][S3, book].

## Operating characteristics
- **Time Complexity:** $O(N \cdot S)$, where $N$ is the number of pixels and $S$ is the average number of splits per ray [G]. Splits increase with distance, so $S$ is not constant [G].
- **Memory Complexity:** $O(N \cdot D)$, where $D$ is the maximum depth of the ray tree [G].
- **Measured Performance:** Avoids the computational waste of uniform oversampling while maintaining image quality [S1]. Performance scales with the complexity of the volume and the FOV [G].
- **Strengths:** Eliminates aliasing and omission of small objects in the distance [S1]. More efficient than uniform oversampling [S1].
- **Limitations:** Increased complexity in ray management [G]. Potential for over-splitting if thresholds are not tuned [G].
- **When to Use:** Perspective rendering of large volumes where small details must be preserved at a distance [G].
- **When Not to Use:** Parallel projection (no divergence) [G]. Small volumes where uniform sampling is sufficient [G].

## Background
Originated in the early 1990s as a solution to the limitations of perspective volume rendering [S1]. Key papers include [S1] (1990) which introduced the adaptive ray splitting approach, and later works by Kreeger et al. [S2, unofficial][S3, book] which proposed optimal splitting and merging. It was developed to address the two major stumbling blocks of perspective projection: space/time efficiency and nonuniform sampling [S1].

## Sources
[S1] An efficient method for volume rendering using perspective projection, https://doi.org/10.1145/99308.99329, fetched 2026-10-26
[S2] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S3] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
[S4] Introduction to volume rendering, https://slidetodoc.com/introduction-to-volume-rendering-presented-by-zvi-devir/, fetched 2026-10-29 (unofficial)

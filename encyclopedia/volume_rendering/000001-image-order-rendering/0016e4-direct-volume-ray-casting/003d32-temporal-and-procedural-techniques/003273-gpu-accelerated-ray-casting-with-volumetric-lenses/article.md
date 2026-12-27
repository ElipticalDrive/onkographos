# GPU-accelerated ray casting with volumetric lenses

Also called: Magic Lens Implementation, Obstruction-free lens, Ray casting with lens distortion, Volumetric lens ray casting, obstruction-free fish-eye lens

## Overview
A volumetric visualization technique that modifies ray paths to push away occluding geometry, creating a magnified, unobstructed view of a target region while preserving the surrounding context [S1]. It solves the problem of inspecting dense volumes where targets and occluders share similar density values, a scenario where standard density filtering fails because it removes both the target and the occluder [S1]. Unlike standard Direct Volume Ray Casting (DVR), which uses straight rays, this method distorts ray trajectories based on lens parameters to "open a hole" in the volume [S1].

## How it works
The method modifies a standard DVR ray caster to incorporate a new ray definition, the lens effect, and local per-voxel Phong lighting parameters [S1]. It is implemented as a multi-pass fragment program pipeline on the GPU [S2].

### Inputs and Outputs
*   **Inputs**: 3D texture containing volume data (density, gradient, color) [S2]; camera parameters (view matrix, projection matrix) [G]; lens parameters (position, size, magnification, active state) [S3, unofficial]; bounding box of the volumetric object [G].
*   **Outputs**: 2D image buffer with the lens-distorted volume rendering [S2].

### Data Structures
The implementation relies on standard GPU fragment program structures [S2]. Specific internal data structures are defined as shader uniforms controlling the lens behavior: `lens_active` (boolean/int), `lens_position` (vec2), `lens_size` (vec2), and `lens_magnification` (float) [S3, unofficial].

### Parameters
*   `lens_active` (boolean/int): Controls if the lens is active [S1][S3, unofficial].
*   `lens_position` (vec2): Normalized screen coordinates (0.0 to 1.0) for the lens center [S3, unofficial].
*   `lens_size` (vec2): Normalized size of the lens area [S3, unofficial].
*   `lens_magnification` (float): Magnification factor for the lens view [S3, unofficial].
*   Animation parameters $\alpha$ and $\beta$: Used to interpolate between straight-line classical DVR ($\alpha=1, \beta=0$) and the actual user-set lens values [S1].

### Steps
The rendering pipeline consists of four passes for magnifier and angular lenses, with variations for feature-based and sampling-rate-based lenses [S2].

1.  **Pass 1: RayDirection**
    Calculate the ray direction for each fragment based on the viewport and lens parameters [S2]. This step determines whether a ray goes through the lens, hits a feature of interest, or calculates the distance to the lens center to achieve specific rendering effects [S2].
    *   *Feature-based lens*: Adds a preliminary pass `RayLensBorder` before Pass 2 [S2].
    *   *Sampling-rate-based lens*: Replaces Pass 1 with `RayStartPoints` [S2].

2.  **Pass 2: RayTfrontback**
    Compute the intersections of each ray with the bounding box of the volumetric object [S2]. Store the distances from the ray start point to the front and back intersection points, denoted as $t_{front}$ and $t_{back}$ [S2].
    *   *Note*: Standard OpenGL front/back face drawing cannot be used because ray directions are not always orthogonal or perspective; custom intersection calculation is required [S2].

3.  **Pass 3: RayCasting**
    Implement a ray traversal algorithm for a given step size [S2]. Access volume data (density, gradient, or color) stored in 3D textures [S2]. The ray direction from Pass 1 and the interval $[t_{front}, t_{back}]$ from Pass 2 define the intersection segment [S2].

4.  **Pass 4: Rendering**
    Render the final image using the computed ray traversal results [S2].

### Pseudocode
The sources do not provide explicit pseudocode for the lens distortion formulas or the complete shader pipeline [S1]. The following Python-like pseudocode implements the standard DVR traversal with the described four-pass structure, using a robust slab method for axis-aligned bounding box (AABB) intersection that correctly handles zero and negative ray direction components.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_ray_direction(fragment_coord, screen_size, lens_position, lens_size, lens_magnification, is_inside_lens):
    # Convert screen coordinates to normalized device coordinates
    ndc_x = (fragment_coord.x / screen_size.x) * 2.0 - 1.0
    ndc_y = -((fragment_coord.y / screen_size.y) * 2.0 - 1.0)
    # Unproject to world space ray direction [G]
    ray_dir = unproject_ray(ndc_x, ndc_y)
    
    # If lens is active and fragment is inside lens area, distort the ray direction
    if is_inside_lens:
        # Specific lens distortion formula not provided in sources [S1]
        # Modifies ray paths to push away occluding geometry [S1]
        ray_dir = apply_lens_distortion(ray_dir, fragment_coord, lens_position, lens_size, lens_magnification)
    return ray_dir

def compute_ray_intersections(ray_origin, ray_dir, bbox_min, bbox_max):
    # Compute intersection of ray with axis-aligned bounding box using the slab method
    # Correctly handles negative and zero direction components
    t_min = -float('inf')
    t_max = float('inf')
    for i in range(3):
        if ray_dir[i] == 0.0:
            # Ray is parallel to the slab; fail if origin is outside
            if ray_origin[i] < bbox_min[i] or ray_origin[i] > bbox_max[i]:
                return -1.0, -1.0
        else:
            t1 = (bbox_min[i] - ray_origin[i]) / ray_dir[i]
            t2 = (bbox_max[i] - ray_origin[i]) / ray_dir[i]
            if t1 > t2:
                t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
        if t_max < t_min:
            return -1.0, -1.0
    if t_max < 0.0:
        return -1.0, -1.0 # Intersection is behind the camera
    return t_min, t_max

def ray_cast(ray_origin, ray_dir, t_front, t_back, volume_texture, step_size):
    color = vec4(0.0)
    alpha = 0.0
    t = t_front
    while t < t_back:
        sample_point = ray_origin + t * ray_dir
        density = sample_volume(volume_texture, sample_point) # [G]
        light_color = compute_phong_lighting(sample_point, density) # [G]
        contribution = light_color * (1.0 - alpha)
        color += contribution * density
        alpha += density * (1.0 - alpha)
        if alpha >= 1.0:
            break
        t += step_size
    return color, alpha

def render():
    for each fragment:
        ray_dir = compute_ray_direction(fragment_coord, screen_size, lens_position, lens_size, lens_magnification, is_inside_lens)
        ray_origin = compute_ray_origin(camera_params) # [G]
        t_front, t_back = compute_ray_intersections(ray_origin, ray_dir, bbox_min, bbox_max)
        if t_front >= 0.0:
            final_color, _ = ray_cast(ray_origin, ray_dir, t_front, t_back, volume_texture, step_size)
            write_to_framebuffer(final_color)
```

### Edge Cases and Pitfalls
*   **Ray Intersection**: Standard OpenGL front/back face drawing cannot be used because ray directions are not always orthogonal or perspective; custom intersection calculation is required [S2].
*   **Animation**: When activating the lens, an animation plays forward to gradually open the lens, with decreasing speed at the end to show where occluders go. When deactivating, the animation plays in reverse [S1].
*   **Performance**: Requires GPU features such as loop, early termination, and branches [S2].

## Operating characteristics
*   **Performance**: Achieves 15 frames per second on a PC with 16 GB RAM and a GeForce GTX TITAN X card for volumes up to $512^3$ voxels at a $1900 \times 1200$ pixels screen resolution [S1].
*   **Hardware Requirements**: Requires modern GPUs with support for loops, early termination, and branches (e.g., NVIDIA GeForce 6800 or later) [S2].
*   **Strengths**: Outperforms standard DVR and transfer function manipulation when occluders and targets share similar density values [S1]. User study with 8 airport security specialists showed predominantly positive Likert scale ratings for ease of use and effectiveness in both untargeted and targeted exploration [S1].
*   **Limitations**: Not suitable for carry-on baggage inspection due to strict time limits of 15 to 20 seconds; better suited for checked baggage where inspection windows extend up to 3 minutes [S1].
*   **Scaling**: Performance is dependent on GPU capabilities and volume size. Large datasets may require downsampling for smoother performance [S3, unofficial].

## Background
The technique was implemented by modifying a standard DVR ray caster publicly available in the NVIDIA CUDA SDK [S1]. It was developed to address challenges in volumetric data exploration, particularly in scenarios where automatic segmentation is not optimal or where density filtering is ineffective [S1].

### Usage Scenarios
*   **Baggage Inspection**: Evaluated on a $283 \times 189 \times 344$ voxel airport CT scan dataset to reveal objects hidden among materials of similar density [S1].
*   **Fluid Flow Visualization**: Applied to a $500^3$ voxel scalar volume converted from 4595 streamlines (183K sample points) using GPU-accelerated kernel density estimation [S1].
*   **Medical Imaging**: Applied to a $512 \times 512 \times 110$ voxel contrast chest CT scan to examine a tumor obscured by tissue of similar density [S1].

## Sources
[S1] Interactive obstruction-free lensing for volumetric data visualization, https://doi.org/10.1109/TVCG.2018.286469, fetched 2026-10-26
[S2] PDF The Magic Volume Lens: An Interactive Focus+Context Technique for ..., https://www3.cs.stonybrook.edu/~mueller/papers/lens_highres.pdf, fetched 2026-10-27
[S3] GitHub - priscilla100/medical_volume_renderer, https://github.com/priscilla100/medical_volume_renderer/, fetched 2026-10-29 (unofficial)

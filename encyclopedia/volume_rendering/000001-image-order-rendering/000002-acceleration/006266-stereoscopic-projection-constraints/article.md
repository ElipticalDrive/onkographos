# Stereoscopic Projection Constraints

Also called: Fast Stereoscopic Volume Rendering with Left-to-Right Projection Constraints, Fast stereoscopic images with ray-traced volume rendering, Left-eye projection constraint method

## Overview
Stereoscopic Projection Constraints is a method for generating stereoscopic volume rendering pairs by calculating the left-eye view first and using its results to constrain the right-eye ray traversal, thereby avoiding redundant voxel evaluations in occluded regions [S1]. It differs from polygon-based stereo methods by achieving significantly higher time savings (80–90% vs 36%) because it avoids voxel evaluations entirely rather than shading interior polygons [S1]. It also differs from standard parallel volume rendering by introducing a global projection boundary that prevents right-eye rays from sampling regions that might be occluded by unknown material beyond the left-eye termination points [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Volumetric dataset (e.g., CT scan), left-eye camera parameters, right-eye camera parameters (displaced parallel projection), early termination threshold (opacity = 1.0) [S1].
*   **Outputs:** Left-eye image, Right-eye image [S1].

**Data Structures:**
*   **Global Maximum Right-Eye Projection Boundary ($B_{\text{max}}$):** A scalar value representing the maximum allowable projection coordinate on the right-eye projection plane [S1]. Initialized to `float('-inf')` [G].
*   **Left-Eye Termination Buffer:** Stores the final accumulation point (or termination point) for each left-eye ray to project to the right-eye plane [S1].
*   **Right-Eye Accumulation State:** Tracks accumulated color, opacity, and current traversal distance for each right-eye ray during constrained traversal [S1].

**Numbered Steps:**

1.  **Left-Eye Rendering:** Calculate all left-eye rays using standard ray-traced volume rendering with early termination [S1]. Early termination occurs when the accumulated opacity reaches 1.0 [S1].
2.  **Project Left-Eye Results:** For each left-eye ray, project its final accumulation point (or termination point) to the corresponding position in the right-eye projection plane using displaced parallel projection [S1].
3.  **Update Global Boundary:** Maintain a global maximum allowable right-eye projection boundary ($B_{\text{max}}$) [S1]. This boundary is defined as the final right-eye projection coordinate of any left-eye ray already evaluated [S1]. No right-eye ray is allowed to project beyond this boundary [S1].
4.  **Constrain Right-Eye Projections:** If a left-eye ray terminates early (opacity=1.0), the corresponding right-eye projection is restricted [S1]. Specifically, no right-eye projection is allowed farther to the right (in the direction of increasing parallax/displacement) than the final projection of any previously evaluated left-eye ray [S1]. This is because unknown material may exist beyond the termination point of the left-eye ray, which could obscure the right-eye view [S1].
5.  **Re-examine Right-Eye Rays:** After all left-eye rays are processed, re-examine the right-eye rays [S1]. Identify any right-eye ray that has not accumulated full opacity AND whose last projection is not on the far side of the volume bounding box [S1].
6.  **Continue Right-Eye Traversal:** For the right-eye rays identified in the previous step, continue the ray traversal from the last projection point into the ray to accumulate the remaining necessary samples [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def stereoscopic_projection_constraints(volume, left_cam, right_cam, step_size=0.5, opacity_threshold=1.0):
    """
    Generates stereoscopic volume rendering pairs using left-to-right projection constraints.
    volume: 3D array with contains(x,y,z)->bool and sample(x,y,z)->(color, opacity)
    left_cam, right_cam: objects with origin, direction, resolution, parallax_offset, and bounding_box_far_x
    """
    width, height = left_cam.resolution
    left_image = [[(0.0, 0.0, 0.0), 0.0] for _ in range(height * width)]
    right_image = [[(0.0, 0.0, 0.0), 0.0] for _ in range(height * width)]
    right_t_end = [0.0] * (height * width)
    right_last_proj_x = [float('-inf')] * (height * width)

    # Global maximum allowable right-eye projection boundary
    B_max = float('-inf')

    # Pass 1: Left-Eye Rendering & Projection
    for y in range(height):
        for x in range(width):
            idx = y * width + x
            left_ray = generate_ray(left_cam, x, y)
            c_acc, a_acc, t_end = ray_march(volume, left_ray, step_size, opacity_threshold)
            left_image[idx] = (c_acc, a_acc)

            # Project termination point to right-eye plane (displaced parallel projection)
            proj_x = project_to_right_plane(t_end, left_ray, right_cam)
            if proj_x > B_max:
                B_max = proj_x

    # Pass 2: Right-Eye Rendering with Constraint
    for y in range(height):
        for x in range(width):
            idx = y * width + x
            right_ray = generate_ray(right_cam, x, y)
            c_acc, a_acc, t_end, last_proj = ray_march_constrained(volume, right_ray, step_size, opacity_threshold, B_max, right_cam)
            right_image[idx] = (c_acc, a_acc)
            right_t_end[idx] = t_end
            right_last_proj_x[idx] = last_proj

    # Pass 3: Re-examine & Continue
    for y in range(height):
        for x in range(width):
            idx = y * width + x
            c_acc, a_acc = right_image[idx]
            t_end = right_t_end[idx]
            last_proj = right_last_proj_x[idx]
            right_ray = generate_ray(right_cam, x, y)

            if a_acc < opacity_threshold:
                # Check if last projection is not on the far side of the volume bounding box
                if not ray_exited_volume(t_end, right_ray, volume):
                    c_cont, a_cont, t_cont = ray_march_continue(volume, right_ray, step_size, opacity_threshold, t_end)
                    alpha_cont = a_cont * (1.0 - a_acc)
                    c_acc = [c_acc[i] + c_cont[i] * alpha_cont for i in range(3)]
                    a_acc = a_acc + a_cont * (1.0 - a_acc)
                    right_image[idx] = (c_acc, a_acc)

    return left_image, right_image

def ray_march(volume, ray, step_size, opacity_threshold):
    c_acc = [0.0, 0.0, 0.0]
    a_acc = 0.0
    t = step_size / 2.0
    while t < ray.length:
        point = ray.origin + t * ray.direction
        if not volume.contains(point):
            break
        color, opacity = volume.sample(point)
        alpha = opacity * (1.0 - a_acc)
        c_acc = [c_acc[i] + color[i] * alpha for i in range(3)]
        a_acc += alpha
        if a_acc >= opacity_threshold:
            break
        t += step_size
    return c_acc, a_acc, t

def ray_march_constrained(volume, ray, step_size, opacity_threshold, B_max, cam):
    c_acc = [0.0, 0.0, 0.0]
    a_acc = 0.0
    t = step_size / 2.0
    last_proj = float('-inf')
    while t < ray.length:
        point = ray.origin + t * ray.direction
        if not volume.contains(point):
            break
        projected_x = project_point_to_plane(point, cam)
        if projected_x > B_max:
            break
        last_proj = projected_x
        color, opacity = volume.sample(point)
        alpha = opacity * (1.0 - a_acc)
        c_acc = [c_acc[i] + color[i] * alpha for i in range(3)]
        a_acc += alpha
        if a_acc >= opacity_threshold:
            break
        t += step_size
    return c_acc, a_acc, t, last_proj

def ray_march_continue(volume, ray, step_size, opacity_threshold, t_start):
    c_acc = [0.0, 0.0, 0.0]
    a_acc = 0.0
    t = t_start
    while t < ray.length:
        point = ray.origin + t * ray.direction
        if not volume.contains(point):
            break
        color, opacity = volume.sample(point)
        alpha = opacity * (1.0 - a_acc)
        c_acc = [c_acc[i] + color[i] * alpha for i in range(3)]
        a_acc += alpha
        if a_acc >= opacity_threshold:
            break
        t += step_size
    return c_acc, a_acc, t

def generate_ray(cam, x, y):
    # Standard ray generation from camera origin through pixel center
    return type('Ray', (), {'origin': cam.origin, 'direction': cam.direction, 'length': 1000.0})()

def project_to_right_plane(t, ray, right_cam):
    # Displaced parallel projection: shift x by parallax offset
    point = ray.origin + t * ray.direction
    return project_point_to_plane(point, right_cam)

def project_point_to_plane(point, cam):
    # For parallel projection, x-coordinate in camera space plus parallax offset
    return point.x + cam.parallax_offset

def ray_exited_volume(t, ray, volume):
    point = ray.origin + t * ray.direction
    return not volume.contains(point)
```

**Parameters:**
*   **Early Termination Threshold:** Opacity value of 1.0 [S1]. When opacity reaches this value, the ray is considered terminated, acting as an occluding object [S1].
*   **Projection Type:** Displaced parallel projection [S1]. Voxels are projected using this method to map left-eye samples to right-eye positions [S1].

**Edge Cases and Pitfalls:**
*   **Poor Data Partitioning:** Poor partitioning of data across nodes can result in several dense blocks, which slightly lowers the overall savings by increasing the number of terminated rays and thus the number of right-eye voxels that must be evaluated solely for the right-eye [S1].
*   **Voxel Count Exceeding 100%:** The total percentage of voxels seen in the right-eye view (retained + right-only) can exceed 100% of left-eye voxels [S1]. This is due to the volume bounding box being calculated for the left-eye (orthogonal traversal), while right-eye rays pass through at an angle, resulting in a longer traversal path [S1].
*   **Unknown Material:** If a left-eye ray terminates early, unknown material may exist beyond the termination point [S1]. The constraint ensures that right-eye rays do not sample regions that could be obscured by this unknown material [S1].

## Operating characteristics
*   **Time Savings:** 81.2% time savings on a 128^3 CT scan at 256x256 resolution and 512 nodes [S1].
*   **Voxel Retention:** 99.4% of left-eye voxels are retained in the right-eye view [S1].
*   **Voxel Ratio:** The ratio of right-only voxels to left-eye voxels is 0.8% [S1].
*   **Comparison to Polygon Methods:** Significantly higher time savings (80–90% vs 36%) compared to polygon-based methods like marching cubes [S1].
*   **Comparison to Splatting:** Achieves similar savings to splatting by using coherence to quickly find affected pixels in the right-eye view [S1].
*   **Scaling:** As the number of nodes increases, the area of the volume rendered by a given node decreases, lowering the probability that a ray will terminate, thus increasing the retained voxels percentage [S1]. However, poor partitioning can lead to dense blocks, lowering savings [S1].

## Background
*   **Origin:** Based on a modified version of Ma, et al.'s parallel volume renderer [S1].
*   **History:** References include [CLLC88] for dividing cubes, [AdHo93] for non-volumetric ray-tracing stereo techniques, [LOCI87] for marching cubes, [ABCHgl] for polygon coherence, and [West90] for splatting [S1].
*   **Usage:** Used for generating stereoscopic images for scientific visualization, providing unambiguous depth information without continuous movement [S1].

## Sources
[S1] Fast stereoscopic images with ray-traced volume rendering, https://digital.library.unt.edu/ark:/67531/metadc1315616/?q=ct volume rendering, fetched 2026-10-28

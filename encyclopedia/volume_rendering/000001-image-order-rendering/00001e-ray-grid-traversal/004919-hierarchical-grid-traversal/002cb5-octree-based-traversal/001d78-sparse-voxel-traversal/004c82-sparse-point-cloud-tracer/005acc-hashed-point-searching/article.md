# Hashed-point searching

Also called: HashPoint

## Overview
Hashed-point searching is an acceleration technique for ray-tracing-based point cloud rendering that transforms the 3D search space into a 2D image plane for hash table lookup [S1]. Unlike traditional rasterization methods that use a z-buffer to retain only the nearest point per pixel, this method projects all points onto the image plane and preserves all points falling within each pixel, storing them in a hash table to enable swift location of point clouds near a camera ray [S1]. It is distinguished by its use of an adaptive searching range determined by the distance between points and the viewpoint, rather than relying on a fixed radius or K-nearest neighbors [S1].

## How it works
**Inputs:**
* Point cloud data: A list of $n$ 3D points $\mathbf{x}^{pc}$ [S1].
* Camera parameters: Focal length $f$, ray origin $\mathbf{o}$ (optical center), pixel dimensions in world coordinates $\Delta x, \Delta y$ derived from calibrated camera parameters, and near/far clipping distances $t_{near}, t_{far}$ [S1].
* Rendering configuration: A base radius parameter corresponding to the minimum radius at $t_{near}$ [S1].

**Outputs:**
* A hash table mapping pixel indices to lists of point indices [S1].
* For a given ray, a set of candidate sample points $\mathbf{x}^{sp}_j$ projected onto the ray, filtered by an adaptive radius [S1].

**Data Structures:**
1. **Point List:** An array of size $n$ storing the original point cloud data [S1]. The order of points is adjusted during construction to reflect Z-order arrangement [S1].
2. **Hash Table:** A dictionary or array where:
   * **Key:** The integer index of a pixel on the 2D image plane [S1].
   * **Value:** A tuple or struct containing:
     * `start_index`: The position (index) of the first point in the Point List that falls on this pixel [S1].
     * `count`: The number of points that fall on this pixel [S1].

**Steps:**
1. Project all points from the point cloud onto the 2D image plane [S1].
2. Arrange the points falling on the same pixel in Z-order (Morton code) to ensure they are stored as closely as possible in sequence in the Point List [S1].
3. Adjust the order of points in the Point List using atomic operations in CUDA [S1].
4. Store the position of each point in the Point List in a hash table where the key is the pixel index and the value includes the position of the first point stored for the current pixel in the Point List, along with the number of points that fall on that pixel [S1].
5. For each pixel, a cone emits from the ray origin $\mathbf{o}$ along the ray direction passing through the pixel center $\mathbf{p_o}$ [S1].
6. Traverse each pixel in the target ray's search kernel and assess the number of associated points per pixel to determine if the search is needed [S1].
7. If required, look up the point list for further judgment using the hash table [S1].
8. Project the identified points onto the ray to form sample point candidates $\mathbf{x}^{sp}_j$ [S1].
9. Compute the adaptive radius $r$ for each candidate and filter points based on this radius [S1].

**Formulas:**
* Pixel disc radius: $\dot{r} = \frac{\Delta x \cdot \Delta y}{\pi}$, where $\Delta x$ and $\Delta y$ are the width and height of the pixel in world coordinates [S1].
* Searching kernel magnitude: $s = 2 \cdot \dot{r}\ddot{r} + 1$, where $\ddot{r}$ is the radius of the larger disc for the searching kernel [S1].
* Adaptive radius: $r = \frac {\|\mathbf {x^{sp}_j}-\mathbf {o}\|_2 \cdot f \ddot {r}}{\|\mathbf {p_o} - \mathbf {o}\|_2 \cdot \sqrt {\left (\sqrt {\|\mathbf {p_o} - \mathbf {o}\|_2^2-f^2}- \ddot {r}\right )^2+f^2}}$, where $f$ is the focal length, $\mathbf{o}$ is the ray origin, $\mathbf{p_o}$ is the pixel center, and $\mathbf{x}^{sp}_j$ is the sample point [S1]. The minimum radius $r_{min}$ occurs at $t_{near}$ and matches the input hyperparameter radius [S1]. As $t$ increases, $r$ increases [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(v1, v2):
    return v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]

def norm(v):
    return math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)

def morton_encode_2d(x, y):
    # Standard 2D Morton code interleaving for pixel coordinates [G]
    x, y = x & 0x3fffffff, y & 0x3fffffff
    x = (x | (x << 16)) & 0x0000ffff0000ffff
    x = (x | (x << 8)) & 0x00ff00ff00ff00ff
    x = (x | (x << 4)) & 0x0f0f0f0f0f0f0f0f
    x = (x | (x << 2)) & 0x3333333333333333
    x = (x | (x << 1)) & 0x5555555555555555
    y = (y | (y << 16)) & 0x0000ffff0000ffff
    y = (y | (y << 8)) & 0x00ff00ff00ff00ff
    y = (y | (y << 4)) & 0x0f0f0f0f0f0f0f0f
    y = (y | (y << 2)) & 0x3333333333333333
    y = (y | (y << 1)) & 0x5555555555555555
    return x | (y << 1)

def project_to_pixel(point, camera_params, width, height):
    # Pinhole projection using calibrated camera parameters [G]
    p_cam = [point[i] - camera_params['o'][i] for i in range(3)]
    p_proj = [dot(camera_params['K'][i], p_cam) for i in range(3)]
    px = p_proj[0] / p_proj[2]
    py = p_proj[1] / p_proj[2]
    return int(px), int(py)

def build_hash_table(points, camera_params, image_width, image_height):
    n = len(points)
    point_morton_data = []
    for i, p in enumerate(points):
        px, py = project_to_pixel(p, camera_params, image_width, image_height)
        pixel_idx = py * image_width + px
        morton_code = morton_encode_2d(px, py)
        point_morton_data.append((pixel_idx, morton_code, i))
    point_morton_data.sort(key=lambda x: (x[0], x[1]))
    hash_table = {}
    point_list = []
    current_pixel_idx = -1
    start_index = 0
    for idx, (pixel_idx, morton_code, original_idx) in enumerate(point_morton_data):
        if pixel_idx != current_pixel_idx:
            if current_pixel_idx != -1:
                hash_table[current_pixel_idx]['count'] = idx - start_index
            current_pixel_idx = pixel_idx
            start_index = idx
            hash_table[current_pixel_idx] = {
                'start_index': idx,
                'count': 0
            }
        point_list.append(original_idx)
    if current_pixel_idx != -1:
        hash_table[current_pixel_idx]['count'] = n - start_index
    return hash_table, point_list

def search_points(ray_origin, ray_direction, pixel_center, t_near, t_far, 
                  hash_table, point_list, points, camera_params, search_kernel_radius):
    f = camera_params['f']
    delta_x = camera_params['delta_x']
    delta_y = camera_params['delta_y']
    r_dot = (delta_x * delta_y) / math.pi
    candidates = []
    kernel_radius = search_kernel_radius
    offset = int(math.ceil(kernel_radius))
    kernel_pixel_indices = []
    for dy in range(-offset, offset + 1):
        for dx in range(-offset, offset + 1):
            kernel_pixel_indices.append((pixel_center[0] + dx, pixel_center[1] + dy))
    for px, py in kernel_pixel_indices:
        pixel_idx = py * camera_params['width'] + px
        if pixel_idx not in hash_table:
            continue
        info = hash_table[pixel_idx]
        start = info['start_index']
        count = info['count']
        for i in range(start, start + count):
            point_idx = point_list[i]
            point_pos = points[point_idx]
            t = dot(point_pos - ray_origin, ray_direction)
            if t < t_near or t > t_far:
                continue
            closest_point_on_ray = ray_origin + t * ray_direction
            distance_to_ray = norm(point_pos - closest_point_on_ray)
            dist_o_to_point = t
            dist_o_to_pixel_center = norm(pixel_center - ray_origin)
            inner_sqrt_arg = dist_o_to_pixel_center**2 - f**2
            if inner_sqrt_arg < 0:
                inner_sqrt_arg = 0
            inner_sqrt = math.sqrt(inner_sqrt_arg)
            denominator_term = math.sqrt((inner_sqrt - search_kernel_radius)**2 + f**2)
            denominator = dist_o_to_pixel_center * denominator_term
            numerator = dist_o_to_point * f * search_kernel_radius
            if denominator == 0:
                continue
            r_adaptive = numerator / denominator
            if distance_to_ray <= r_adaptive:
                candidates.append(closest_point_on_ray)
    return candidates
```

**Edge Cases and Pitfalls:**
* **Sparsity Holes:** If the point cloud is sparse, a ray cone might contain no points, causing holes in rendering [S1]. The method mitigates this by using a larger disc radius $\ddot{r}$ for the searching kernel, expanding the search area beyond the immediate pixel [S1].
* **Precision:** The adaptive radius calculation involves square roots and divisions [S1]. The minimum radius $r_{min}$ occurs at $t_{near}$ and matches the input hyperparameter radius [S1].
* **Query Complexity:** The hash table lookup and point list traversal maintain a query complexity of $O(1)$ per pixel [S1].

## Operating characteristics
* **Time Complexity:** Construction requires $O(n)$ for $n$ points, with $O(1)$ per point adjustment during reordering [S1]. Query complexity remains $O(1)$ per pixel lookup [S1]. Total search complexity is $O(n + mq)$, where $m$ is the number of rays and $q$ is the average number of points falling in the radius of each ray [S1].
* **Memory Complexity:** The method requires $O(n)$ memory to store the point list and hash table entries [S1].
* **Strengths:** The paradigm shifts from "ray seeking point" to "point seeking ray," which is efficient for sparse point clouds [S1]. The adaptive radius reduces noise from irrelevant points and avoids the fixed radius or K-nearest neighbor limitations [S1]. High efficiency is achieved through hash table lookup and atomic operations [S1].
* **Limitations:** The source implementation requires CUDA for efficient atomic reordering [S1]. Performance depends on point distribution; highly clustered points may lead to hash collisions or large buckets, though the hash table structure handles this via arrays [S1]. The method is designed for neural rendering contexts where feature aggregation is performed on the primary surface [S1].

## Background
Hashed-point searching, also known as HashPoint, was introduced in the paper "HashPoint: Accelerated Point Searching and Sampling for Neural Rendering" [S1]. The method was developed to address the inefficiencies of traditional 3D point cloud searching in neural rendering pipelines [S1]. It draws inspiration from Morton code (Z-order) for spatial indexing and volume rendering techniques for sample point selection [S1]. The approach is particularly relevant for novel view synthesis and 3D Gaussian Splatting variants that rely on sparse point cloud representations [S1].

## Sources
[S1] HashPoint: Accelerated Point Searching and Sampling for Neural Rendering, https://doi.org/10.1109/cvpr52733.2024.00427, fetched 2026-10-27

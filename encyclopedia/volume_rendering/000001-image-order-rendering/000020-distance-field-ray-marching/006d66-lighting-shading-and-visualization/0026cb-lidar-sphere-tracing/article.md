# Lidar Sphere Tracing


## Overview
Lidar Sphere Tracing is a rendering technique that uses sphere tracing to detect surface intersections (Lidar points) from a camera, stores them in a point cloud, and projects these points onto the framebuffer for visualization, rather than rendering the full volumetric or geometric scene directly [S1, unofficial]. It differs from standard sphere tracing by decoupling intersection detection from final pixel shading, often using the resulting point cloud for occlusion-based shading or as input for neural feature aggregation [S1, unofficial][S2].

## How it works
**Inputs:** Camera parameters (center, orientation angles, focal length, viewport dimensions), world distance field (via `minDist` function), and rendering parameters (`max_spheres`, `sphere_detect_size`, `lidar_density`, `max_lidar_points`) [S1, unofficial].
**Outputs:** A framebuffer (1D array of `uint32_t`) and a Lidar point cloud (deque of `vec3`) [S1, unofficial].

**Data Structures:**
*   **Framebuffer:** 1D array of `uint32_t` with size `image_width * image_height`. Memory layout is row-major, indexed by `screen_x + image_width * screen_y` [S1, unofficial]. Format is ARGB8888 (Alpha 8, Red 8, Green 8, Blue 8) [S1, unofficial].
*   **Lidar Point Cloud:** `std::deque<vec3>` storing 3D hit positions [S1, unofficial]. Maintains a maximum size `max_lidar_points`; if exceeded, the oldest point (front) is removed [S1, unofficial].
*   **Camera:** Stores `camera_center` (vec3), `angle_x`, `angle_y` (double), `focal_length` (double), `image_width`, `image_height`, `pixel_width`, `pixel_height`, `viewport_width`, `viewport_height` [S1, unofficial].

**Parameters:**
*   `max_spheres`: Maximum sphere tracing iterations per ray. Default: 100 [S1, unofficial].
*   `sphere_detect_size`: Minimum distance threshold to accept a hit. Default: 0.01 [S1, unofficial].
*   `lidar_density`: Controls sampling rate. A ray is cast only if `(int)((double)rand() / RAND_MAX * lidar_density) == 1` [S1, unofficial]. Higher values result in sparser point clouds [S1, unofficial]. Default: 2 [S1, unofficial].
*   `max_lidar_points`: Maximum capacity of the Lidar point cloud buffer. Default: 1,400,000 [S1, unofficial].

**Steps:**

1.  **Initialize Viewport:** Calculate `image_height = (int)(image_width / aspect_ratio)`, `viewport_width = 2 * focal_length * tan(fov/2)`, `viewport_height = viewport_width / aspect_ratio`, `pixel_width = viewport_width / image_width`, `pixel_height = viewport_height / image_height` [S1, unofficial].
2.  **Cast Lidar Rays:** For each pixel `(i, j)` in the image:
    a.  Check if a ray should be cast: `if ((int)((double)rand() / RAND_MAX * lidar_density) != 1) continue;` [S1, unofficial].
    b.  Calculate pixel location in 3D space relative to camera center:
        `pixel_loc = camera_center + vec3(-viewport_width/2, -viewport_height/2, focal_length) + vec3(i*pixel_width, j*pixel_height, 0) + vec3(pixel_width*0.5, pixel_height*0.5, 0)` [S1, unofficial].
    c.  Transform pixel direction:
        `translated_pixel = pixel_loc - camera_center` [S1, unofficial].
        `translated_pixel = rotateX(translated_pixel, angle_y)` [S1, unofficial].
        `translated_pixel = rotateY(translated_pixel, angle_x)` [S1, unofficial].
    d.  Perform sphere tracing:
        i.   Initialize `length = 0.0`.
        ii.  Normalize direction: `direction = unit_vector(translated_pixel)`.
        iii. Loop `sphere_count` from 0 to `max_spheres - 1`:
             *   `dist_to_obj = world.minDist(direction * length + camera_center)` [S1, unofficial].
             *   If `dist_to_obj < sphere_detect_size`, return hit point `hit_point = camera_center + direction * length` and stop tracing [S1, unofficial].
             *   `length += dist_to_obj`
        iv.  If loop completes without hit, no point is added [S1, unofficial].
    e.  If a hit point is found, add it to `lidar_points` [S1, unofficial]. If `lidar_points.size() > max_lidar_points`, `lidar_points.pop_front()` [S1, unofficial].
3.  **Render Lidar Points:** For each `point` in `lidar_points`:
    a.  Translate: `v = point - camera_center` [S1, unofficial].
    b.  Rotate by negative camera angles:
        `v = rotateY(v, -angle_x)` [S1, unofficial].
        `v = rotateX(v, -angle_y)` [S1, unofficial].
    c.  Check visibility: If `v.z() <= 1e-6`, skip (point is behind or on camera plane) [S1, unofficial].
    d.  Calculate screen coordinates:
        `x_img = (focal_length * v.x()) / v.z()` [S1, unofficial].
        `y_img = (focal_length * v.y()) / v.z()` [S1, unofficial].
        `screen_x = (int)(image_width / 2 + x_img / pixel_width)` [S1, unofficial].
        `screen_y = (int)(image_height / 2 + y_img / pixel_height)` [S1, unofficial].
    e.  If `screen_x` and `screen_y` are within bounds, write color `0xFFFF0000` (red with alpha) to `framebuffer[screen_x + image_width * screen_y]` [S1, unofficial].
4.  **Render Occlusion Count (Standard Pixels):** For each pixel `(x, y)`:
    a.  Cast a ray using sphere tracing (similar to step 2d, but returns step count) [S1, unofficial].
    b.  If `steps != 0`:
        i.   If `0x00030303 * step_count > 0x0FFFFFF`, set `framebuffer[x + image_width * y] = 0xFF000000` (black) [S1, unofficial].
        ii.  Else, `framebuffer[x + image_width * y] = 0xFF000000 + 0x00FFFFFF - 0x00030303 * step_count` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random
import collections

class Vec3:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z
    def __add__(self, other):
        return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)
    def __sub__(self, other):
        return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)
    def __mul__(self, scalar):
        return Vec3(self.x * scalar, self.y * scalar, self.z * scalar)
    def __rmul__(self, scalar):
        return self.__mul__(scalar)
    def x(self): return self.x
    def y(self): return self.y
    def z(self): return self.z

class Ray:
    def __init__(self, origin, direction):
        self.origin = origin
        self.direction = direction

def rotateX(v, angle):
    c, s = math.cos(angle), math.sin(angle)
    return Vec3(v.x(), c * v.y() - s * v.z(), s * v.y() + c * v.z())

def rotateY(v, angle):
    c, s = math.cos(angle), math.sin(angle)
    return Vec3(c * v.x() + s * v.z(), v.y(), -s * v.x() + c * v.z())

def unit_vector(v):
    length = math.sqrt(v.x()**2 + v.y()**2 + v.z()**2)
    if length == 0: return Vec3(0, 0, 0)
    return Vec3(v.x()/length, v.y()/length, v.z()/length)

def sphere_cast_occlusion(ray, world, max_spheres, sphere_detect_size):
    length = 0.0
    steps = 0
    for _ in range(max_spheres):
        dist_to_obj = world.min_dist(ray.origin + ray.direction * length)
        steps += 1
        if dist_to_obj < sphere_detect_size:
            return steps
        length += dist_to_obj
    return 0

def render_lidar_sphere_tracing(camera, world, framebuffer, image_width, image_height):
    fov = camera.fov
    focal_length = camera.focal_length
    aspect_ratio = camera.aspect_ratio
    image_height = int(image_width / aspect_ratio)
    viewport_width = 2 * focal_length * math.tan(fov / 2)
    viewport_height = viewport_width / aspect_ratio
    pixel_width = viewport_width / image_width
    pixel_height = viewport_height / image_height
    
    camera.image_height = image_height
    camera.pixel_width = pixel_width
    camera.pixel_height = pixel_height
    camera.viewport_width = viewport_width
    camera.viewport_height = viewport_height

    lidar_points = collections.deque()
    max_lidar_points = camera.max_lidar_points

    pixel_00_not_rotated = camera.camera_center + Vec3(-viewport_width / 2, -viewport_height / 2, focal_length)
    half_pixel_offset = Vec3(pixel_width * 0.5, pixel_height * 0.5, 0)

    for i in range(image_width):
        for j in range(image_height):
            if int((random.random() * camera.lidar_density)) != 1:
                continue
            
            pixel_loc = pixel_00_not_rotated + Vec3(i * pixel_width, j * pixel_height, 0) + half_pixel_offset
            translated_pixel = pixel_loc - camera.camera_center
            translated_pixel = rotateX(translated_pixel, camera.angle_y)
            translated_pixel = rotateY(translated_pixel, camera.angle_x)
            
            r = Ray(camera.camera_center, translated_pixel)
            r.direction = unit_vector(r.direction)
            
            length = 0.0
            hit_point = None
            for _ in range(camera.max_spheres):
                dist_to_obj = world.min_dist(r.origin + r.direction * length)
                if dist_to_obj < camera.sphere_detect_size:
                    hit_point = r.origin + r.direction * length
                    break
                length += dist_to_obj
            
            if hit_point is not None:
                lidar_points.append(hit_point)
                if len(lidar_points) > max_lidar_points:
                    lidar_points.popleft()

    for point in lidar_points:
        v = point - camera.camera_center
        v = rotateY(v, -camera.angle_x)
        v = rotateX(v, -camera.angle_y)
        
        if v.z() <= 1e-6:
            continue
            
        x_img = (focal_length * v.x()) / v.z()
        y_img = (focal_length * v.y()) / v.z()
        
        screen_x = int(image_width / 2 + x_img / pixel_width)
        screen_y = int(image_height / 2 + y_img / pixel_height)
        
        if 0 <= screen_x < image_width and 0 <= screen_y < image_height:
            framebuffer[screen_x + image_width * screen_y] = 0xFFFF0000

    for x in range(image_width):
        for y in range(image_height):
            pixel_loc = pixel_00_not_rotated + Vec3(x * pixel_width, y * pixel_height, 0) + half_pixel_offset
            translated_pixel = pixel_loc - camera.camera_center
            translated_pixel = rotateX(translated_pixel, camera.angle_y)
            translated_pixel = rotateY(translated_pixel, camera.angle_x)
            r = Ray(camera.camera_center, translated_pixel)
            r.direction = unit_vector(r.direction)
            
            step_count = sphere_cast_occlusion(r, world, camera.max_spheres, camera.sphere_detect_size)
            
            if step_count != 0:
                if 0x00030303 * step_count > 0x0FFFFFF:
                    framebuffer[x + image_width * y] = 0xFF000000
                else:
                    framebuffer[x + image_width * y] = 0xFF000000 + 0x00FFFFFF - 0x00030303 * step_count
```

## Subtopics

### Lidar Feature Query
A variant where Lidar points are used to encode neural features for NeRF-like rendering [S2]. For each sample point $x$ along the ray, a Fixed Radius Nearest Neighbors (FRNN) search finds $K$-nearest Lidar points within radius $R$ [S2]. If neighbors $S_{xK}$ exist, their features $f_i$ and relative positions $(x - p_i)$ are passed through an MLP $F$ to get neural scene descriptions $f_{i,x}$ [S2]. The final Lidar encoding $\phi_L(x)$ is aggregated using inverse-distance weighting: $w_i = 1 / \|p_i - x\|$, and $\phi_L(x) = \frac{\sum_{i \in S_{xK}} w_i f_{i,x}}{\sum_{i \in S_{xK}} w_i}$ if $S_{xK}$ is not empty, else 0 [S2]. Parameters: $K=6$, $R=0.3$m [S2].

## Operating characteristics
Not given in the sources.

## Background
Originated from an unofficial GitHub repository by kuvsamja, providing a C++ implementation using SDL2 and OpenMP for real-time Lidar visualization via sphere tracing [S1, unofficial]. The concept of using Lidar points for neural feature encoding in NeRFs was later formalized in "LidaRF: Delving into Lidar for Neural Radiance Field on Street Scenes" [S2].

## Sources
[S1] kuvsamja/lidar-sphere-tracing, https://github.com/kuvsamja/lidar-sphere-tracing, fetched 2026-10-26 (unofficial)
[S2] LidaRF: Delving into Lidar for Neural Radiance Field on Street Scenes, https://doi.org/10.1109/cvpr52733.2024.01850, fetched 2026-10-26

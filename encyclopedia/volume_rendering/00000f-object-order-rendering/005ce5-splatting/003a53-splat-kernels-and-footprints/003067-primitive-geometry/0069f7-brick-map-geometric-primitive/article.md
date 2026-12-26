# Brick Map Geometric Primitive

Also called: BKM geometric primitive, brickmap geometry

## Overview
The Brick Map Geometric Primitive is a hierarchical 3D data structure for representing textures on surfaces and in volumes, extended in PRMan 13.0 to function as a first-class geometric primitive alongside polygon meshes, NURBS, and subdivision surfaces [S1]. It solves the problem of efficiently rendering large, complex datasets by storing data in multi-resolution bricks that are loaded on demand and cached during rendering [S1]. Unlike standard voxel splatting that treats voxels as simple cubes, this method explicitly renders each brick voxel as a disk to handle silhouettes and transparency, with specific fallback behavior when position and normal data are not baked [S1].

## How it works
**Inputs and Outputs:**
- **Input:** A Brick Map file containing hierarchical data bricks, where each voxel may store Color ($C_s$), Opacity ($O_s$), Position ($P$), and Normal ($N$) [S1].
- **Output:** A rendered image via the Reyes rasterization algorithm, or ray intersection results for ray tracing [S1].

**Data Structures:**
The brick map organizes data into hierarchical bricks across multiple levels of detail [S1]. Level 0 represents the coarsest resolution [S1]. Each voxel stores attributes such as color, opacity, position, and normal [S1]. If $P$ and $N$ are not baked, the rendering system defaults to centering the primitive at the voxel center and facing it toward the camera [S1].

**Numbered Steps:**

1. **Selection of LOD:** Determine the appropriate level of detail based on the screen size of the primitive and the `ShadingRate` [S1]. For ray tracing, select the level based on the ray differential size [S1].
2. **Loading:** Read the required bricks on demand at the selected size and cache them in a brick cache [S1].
3. **Primitive Definition:** Each voxel in the brick map is treated as a geometric primitive [S1]. Position uses baked $P$ data if present, otherwise centers at the voxel center [S1]. Orientation uses baked $N$ data if present, otherwise faces toward the camera [S1]. Attributes use $C_s$ and $O_s$ from the brick map if present, otherwise fall back to the global `Color` and `Opacity` attributes [S1].
4. **Rasterization:** Render each brick voxel as a disk [S1]. If $P$ and $N$ are not baked, the disk is centered at the voxel center and faces the camera, which can cause silhouette bloat [S1].
5. **Compositing:** For volume brick maps, all semitransparent brick voxels are alpha-composited during rendering [S1].
6. **Ray Tracing:** Select the LOD based on ray differential size [S1]. When a ray hits a semitransparent brick voxel, it continues to the next voxel, composing colors and opacities along the ray path via ray marching [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def length(v):
    return math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)

def normalize(v):
    l = length(v)
    if l == 0: return [0.0, 0.0, 0.0]
    return [v[0]/l, v[1]/l, v[2]/l]

def render_brick_map(brick_map, shading_rate, camera_pos):
    lod = select_lod(brick_map, shading_rate)
    bricks = load_bricks(brick_map, lod)
    image = create_buffer()
    for brick in bricks:
        for voxel in brick.voxels:
            p = voxel.position if voxel.has_position() else voxel.center
            n = voxel.normal if voxel.has_normal() else normalize([camera_pos[i] - p[i] for i in range(3)])
            c = voxel.color if voxel.has_color() else brick_map.global_color
            a = voxel.opacity if voxel.has_opacity() else brick_map.global_opacity
            rasterize_disk(image, p, n, voxel.radius, c, a)
    return image

def ray_trace_brick_map(brick_map, ray_origin, ray_dir, step_size):
    ray_dir_norm = normalize(ray_dir)
    t = 0.0
    acc_color = [0.0, 0.0, 0.0]
    acc_alpha = 0.0
    max_steps = 1000
    for _ in range(max_steps):
        point = [ray_origin[i] + ray_dir_norm[i] * t for i in range(3)]
        voxel = get_voxel_at(brick_map, point)
        if voxel is not None and voxel.has_opacity():
            a = voxel.opacity
            c = voxel.color
            acc_color = [acc_color[i] * (1 - a) + c[i] * a for i in range(3)]
            acc_alpha = acc_alpha * (1 - a) + a
            if acc_alpha >= 0.999:
                break
        t += step_size
    return acc_color, acc_alpha

def select_lod(brick_map, shading_rate):
    # [G] Standard LOD selection based on screen projection
    return max(0, min(len(brick_map.levels) - 1, int(shading_rate / brick_map.bounding_box_screen_size)))

def load_bricks(brick_map, lod):
    # [G] Standard cache lookup
    return brick_map.levels[lod].bricks

def rasterize_disk(image, p, n, radius, color, alpha):
    # [G] Standard disk rasterization
    bbox = compute_disk_aabb(p, n, radius)
    for pixel in image.pixels_in_bbox(bbox):
        weight = evaluate_disk_footprint(pixel, p, n, radius)
        a_splat = alpha * weight
        c_splat = [color[i] * weight for i in range(3)]
        image.composite(pixel, c_splat, a_splat)

def compute_disk_aabb(p, n, radius):
    # [G] Standard AABB for disk
    return [p[i] - radius for i in range(3)], [p[i] + radius for i in range(3)]

def evaluate_disk_footprint(pixel, p, n, radius):
    # [G] Standard disk footprint
    dist = length([pixel[i] - p[i] for i in range(3)])
    return 1.0 if dist <= radius else 0.0

def get_voxel_at(brick_map, point):
    # [G] Standard grid lookup
    coords = [(point[i] - brick_map.origin[i]) / brick_map.voxel_size for i in range(3)]
    if all(0 <= coords[i] < brick_map.grid_size for i in range(3)):
        return brick_map.get_voxel(coords)
    return None

def create_buffer():
    # [G] Standard buffer allocation
    return ImageBuffer(width=1024, height=1024)
```

**Parameters:**
- **ShadingRate:** Controls the granularity of the brick rendering. Higher values reveal the disk nature of voxels. Lower values help with thin geometry representation at the cost of increased file size [S1].

**Edge Cases and Pitfalls:**
- **Silhouette Bloat:** If $P$ and $N$ data are not baked, disks are centered at voxel centers and face the camera, leading to bloated silhouettes [S1].
- **Thin Geometry:** For long thin geometry (e.g., cylinders), points are far apart along the length, requiring large radii to cover gaps, causing significant silhouette bloat [S1]. The workaround is to reduce `ShadingRate` during baking and rendering, which increases file size [S1].
- **Motion Blur:** Deformation motion blur is not supported in PRMan 13.0.4 [S1].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Efficient handling of large datasets; supports both surface and volume rendering; integrates with the Reyes algorithm and ray tracing [S1].
- **Limitations:** Silhouette quality degrades without baked $P$ and $N$ data; thin geometry requires careful tuning of `ShadingRate` [S1].
- **When to Use:** Suitable for rendering large point clouds, surfaces, and volumes where hierarchical data access is beneficial [S1].
- **When Not to Use:** When high-fidelity silhouettes are critical without baked $P/N$ data, or when deformation motion blur is required, as it is not supported in PRMan 13.0.4 [S1].

## Background
The Brick Map Geometric Primitive was introduced in PRMan 12.0 as a 3D data structure for textures on surfaces and in volumes [S1]. It was extended in PRMan 13.0 to function as a geometric primitive on equal footing with quadrics, polygon meshes, NURBS patches, and subdivision surfaces [S1]. This extension allows brick maps to be rendered using the Reyes algorithm, ray traced, motion blurred, shaded, and displacement mapped [S1].

## Sources
[S1] The Brick Map Geometric Primitive, https://smartcg.com/tech/cg/refs/man/RMS_1.0/rman/prman_technical_rendering/AppNotes/brickmapgprim.html, fetched 2026-10-28
